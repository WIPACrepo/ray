"""
Ray Serve V2 inference server implementation for a generic runtime backend.

Implements the KServe Open Inference Protocol
(V2) HTTP API so existing clients using ray_serve.py work unchanged.

"""

import asyncio
import dataclasses as dc
import importlib.metadata
import logging
import time
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from packaging.version import Version
from ray import serve  # type: ignore[unresolved-import,import-untyped]
from rest_tools.utils import OpenIDAuth
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from wipac_dev_tools import from_environment_as_dataclass
from wipac_dev_tools.logging_tools import LoggerLevel

from inference_backend import *


@dc.dataclass(frozen=True)
class EnvConfig:
    """Environment variables."""

    AUTH_AUDIENCE: str = "ray-serve"
    AUTH_OPENID_URL: str = "https://keycloak.icecube.wisc.edu/auth/realms/IceCube"

    CI: bool = False  # github actions sets this to 'true'
    LOG_LEVEL: LoggerLevel = "INFO"


ENV = from_environment_as_dataclass(EnvConfig)  # pyright: ignore
LOGGER = logging.getLogger("ray")
LOGGER.setLevel(ENV.LOG_LEVEL)


def _pkg_version(pkg: str) -> str:
    """Return the installed version of a package, or 'unknown' if not found."""
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


# ASGI Middleware class for FastAPI to route to root "/" to ""
# since we set the the route prefix from the ServeConfig and not in FastAPI
class EmptyPathToSlash:
    """If the path left after the route_prefix is empty, make it '/'."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] == "http":
            root = scope.get("root_path", "")
            path = scope["path"]
            remainder = path[len(root) :] if root and path.startswith(root) else path
            if remainder == "":
                scope = dict(scope)
                scope["path"] = path + "/"
                if scope.get("raw_path", None):
                    scope["raw_path"] = scope["raw_path"] + b"/"
        await self.app(scope, receive, send)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
class Auth:
    """
    A wrapper around OpenIDAuth that validates the Keycloak Bearer token.

    OpenIDAuth is instantiated once at module load. It fetches Keycloak's
    .well-known/openid-configuration and caches public keys for offline JWT
    validation.
    """

    _openid_auth: OpenIDAuth | None = (
        None
        if ENV.CI  # no auth checks in CI
        else OpenIDAuth(ENV.AUTH_OPENID_URL, audience=ENV.AUTH_AUDIENCE)
    )
    _bearer = HTTPBearer(auto_error=False)

    _AUTH_ROLE = "admin"  # we can update this and/or add more roles later (parametrized by caller)

    @staticmethod
    async def require_auth(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    ) -> dict[str, Any]:
        """FastAPI dependency that validates the Keycloak Bearer token.

        Returns the decoded JWT claims on success.
        Raises HTTP 403 on missing token, invalid token, or missing 'admin' role.
        """
        if Auth._openid_auth is None:
            return {}  # Auth disabled

        if credentials is None:
            LOGGER.warning("auth rejected: missing authorization header")
            raise HTTPException(status_code=403, detail="missing authorization header")

        try:
            claims = Auth._openid_auth.validate(credentials.credentials)
        except Exception as exc:
            LOGGER.warning(f"auth rejected: invalid token: {exc}")
            raise HTTPException(status_code=403, detail="invalid token") from exc

        # Keycloak client roles live under resource_access.<client_id>.roles.
        roles: list[str] = (
            claims.get("resource_access", {})
            .get(ENV.AUTH_AUDIENCE, {})
            .get("roles", [])
        )

        if Auth._AUTH_ROLE not in roles:
            LOGGER.warning(
                f"auth rejected: missing role {Auth._AUTH_ROLE!r}  present={roles}"
            )
            raise HTTPException(status_code=403, detail="insufficient role")
        return claims


# ---------------------------------------------------------------------------
# FastAPI api (shared across all replicas via Ray Serve ingress)
# ---------------------------------------------------------------------------

api = FastAPI()
api.add_middleware(EmptyPathToSlash)


# ---------------------------------------------------------------------------
# GenericServe Deployment
# ---------------------------------------------------------------------------


@serve.deployment()
@serve.ingress(api)
class GenericServe:
    """Ray Serve deployment serving an InferenceBackend

    This should be configured via a ServeConfigV2: https://docs.ray.io/en/latest/serve/production-guide/config.html
    """

    def __init__(self, config: dict):
        self.config = BackendConfig(**config)
        self.backend = create_backend(self.config)
        self.backend.load()

        self._batch_inference.set_max_batch_size(  # ty: ignore[missing-attribute] # type: ignore[attr-defined,reportAttributeAccessIssue]
            self.backend.batch_max_size
        )
        self._batch_inference.set_batch_wait_timeout_s(  # ty: ignore[missing-attribute] # type: ignore[attr-defined,reportAttributeAccessIssue]
            self.backend.batch_wait_time_out_s
        )

        LOGGER.info(
            f"Serve deployment ready  "
            f"model={self.backend.model_name!r} version={self.backend.model_version}  "
            f"model path: {self.backend.model_path} "
            f"auth={'disabled (CI)' if ENV.CI else 'enabled'}"
        )
        LOGGER.info(
            f"runtime backend and versions:  "
            f"backend={self.backend.version()} "
            f"server={_pkg_version('i3-ray-server')}  "
            f"ray={_pkg_version('ray')}"
        )
        LOGGER.info(
            f"Input/Output tensors:  "
            f"inputs: \n{self.backend.model_metadata['inputs']}\n"
            f"outputs: \n{self.backend.model_metadata['outputs']}"
        )
        LOGGER.info(
            f"batching:  max_size={self.backend.options_get('batch_max_size')}  "
            f"wait_timeout={self.backend.options_get('batch_wait_timeout_s')}s"
        )

    @api.get("/ready")
    async def model_ready(
        self,
        _claims: Annotated[dict, Depends(Auth.require_auth)],
    ):
        """Model readiness probe."""
        LOGGER.debug(
            f"model_ready  model={self.backend.model_name!r} version={self.backend.model_version}"
        )
        return {"ready": True}

    @api.get("/")
    async def model_metadata(
        self,
        _claims: Annotated[dict, Depends(Auth.require_auth)],
    ):
        """Return V2 model metadata including input/output tensor specs."""
        # _MODEL_METADATA is fully populated in __init__ from the ONNX session,
        # so it can be returned directly.
        LOGGER.debug(
            f"model_metadata  model={self.backend.model_name!r} version={self.backend.model_version}"
        )
        return self.backend.model_metadata

    @api.post("/warm")
    async def warm(
        self,
        _claims: Annotated[dict, Depends(Auth.require_auth)],
    ):
        """Warm Exection Provider by running inference with zeroed tensor input array."""
        try:
            result = await self.backend.warm()
        except Exception as exc:
            LOGGER.error(f"warm failed {exc}")
            raise

        data = result.flatten().tolist()

        return {
            "id": "warm",
            "model_name": self.backend.model_name,
            "model_version": self.backend.model_version,
            "outputs": [
                {
                    "name": self.backend.model_metadata["outputs"][0]["name"],
                    "datatype": self.backend.model_metadata["outputs"][0]["datatype"],
                    "shape": self.backend.model_metadata["outputs"][0]["shape"],
                    "data": data,
                }
            ],
        }

    @api.post("/infer")
    async def infer(
        self,
        http_request: Request,
        _claims: Annotated[dict, Depends(Auth.require_auth)],
    ):
        """Accept a V2 infer request and return a V2 infer response."""
        request = await http_request.json()
        request_id = request.get("id", "")
        inputs = request.get("inputs", [])

        if not inputs:
            LOGGER.warning(f"infer rejected: no inputs  id={request_id[:8]!r}")
            raise HTTPException(status_code=400, detail="No inputs provided")
        # Currently only supporting single-input models.
        if len(inputs) != 1:
            LOGGER.warning(
                f"infer rejected: expected 1 input tensor, got {len(inputs)}  "
                f"id={request_id[:8]!r}"
            )
            raise HTTPException(
                status_code=400,
                detail=f"Expected 1 input tensor, got {len(inputs)}",
            )
        tensor = inputs[0]
        input_shape = tensor.get("shape", [])
        LOGGER.debug(f"infer request  id={request_id[:8]!r} shape={input_shape}")

        dtype = InferenceBackend.V2_DTYPE_TO_NUMPY.get(
            tensor.get("datatype", "FP16"), np.float16
        )
        input_array = np.array(tensor["data"], dtype=dtype).reshape(tensor["shape"])

        t0 = time.monotonic()
        try:
            result = await self._batch_inference(input_array)
        except Exception as exc:
            LOGGER.error(
                f"infer failed  id={request_id[:8]!r} shape={input_shape}: {exc}"
            )
            raise

        LOGGER.info(
            f"infer  id={request_id[:8]!r}  "
            f"in={input_shape}  out={list(result.shape)}  "
            f"{(time.monotonic() - t0) * 1000:.1f}ms"
        )

        data = (result.flatten().tolist(),)

        return {
            "id": request_id,
            "model_name": self.backend.model_name,
            "model_version": self.backend.model_version,
            "outputs": [
                {
                    "name": self.backend.model_metadata["outputs"][0]["name"],
                    "datatype": self.backend.model_metadata["outputs"][0]["datatype"],
                    "shape": list(result.shape),
                    "data": data,
                }
            ],
        }

    @serve.batch(
        batch_size_fn=lambda arrays: sum(len(a) for a in arrays),
    )
    async def _batch_inference(
        self, input_arrays: list[npt.NDArray[Any]]
    ) -> list[npt.NDArray[Any]]:
        """Ray Serve collects individual infer() calls into a batch here
        reconfigure is ran to set appropriate batch size and timeouts on infer from user_config in ServeConfig
        """
        # Stack individual requests into a single batched array.
        batched = np.concatenate(input_arrays, axis=0)

        LOGGER.debug(
            f"_run_inference: batching {len(input_arrays)} request(s) → shape {batched.shape}"
        )

        output = await self.backend.infer(batched)

        # Split the batched output back into per-request arrays.
        # np.split with an empty index list (single request case) correctly
        # returns [batched_result] unchanged.
        sizes = [arr.shape[0] for arr in input_arrays]
        split_indices: list[int] = np.cumsum(sizes)[:-1].tolist()

        return list(np.split(output, split_indices))


# ---------------------------------------------------------------------------
# Gateway Deployment
# ---------------------------------------------------------------------------


@serve.deployment(num_replicas=1)
@serve.ingress(api)
class Gateway:
    """Gateway app to handle KServe V2 API endpoints for server liveness and readiness

    Also provides endpoints for latest model verssion readiness and infer for other Ray Serve deployments.
    """

    def __init__(self, models: list[dict]):
        # list of models from ServeConfigV2 args "models" dict
        self.models = models
        # Ray Serve deployment handles
        self._handles = {}

    def _handle(self, app: str):
        """Return Ray Serve app handle"""
        if app not in self._handles:
            self._handles[app] = serve.get_app_handle(app)
        return self._handles[app]

    def _latest(self, name: str) -> dict:
        """Return latest version for a model"""
        versions = [m for m in self.models if m["name"] == name]
        if not versions:
            raise HTTPException(404, f"unknown model {name!r}")
        return max(versions, key=lambda m: Version(m["version"]))

    async def _is_ready(self, app: str, *args) -> bool:
        """Check API /ready on model for serve app handle"""
        try:
            return await asyncio.wait_for(
                self._handle(app).options(method_name="model_ready").remote(*args),
                timeout=2,
            )
        except TimeoutError:
            return False

    @api.get("/")
    async def server_metadata(self):
        """Return server metadata"""
        return {"name": "ray-serve-inference", "version": "1.0", "extensions": []}

    @api.get("/health/ready")
    async def ready(
        self,
        _claims: Annotated[dict, Depends(Auth.require_auth)],
    ):
        """
        Check status of all available models.

        Raise 503 if any one model is not ready.
        """
        results = await asyncio.gather(
            *(self._is_ready(m["application"], _claims) for m in self.models)
        )
        if not all(results):
            raise HTTPException(503, "one or more models not ready")
        return Response(status_code=200)

    @api.get("/health/live")
    async def live(self):
        """GET return if is server is up"""
        return {"ready": True}

    @api.get("/models/{name}/ready")
    async def model_ready(
        self,
        name: str,
        response: Response,
        _claims: Annotated[dict, Depends(Auth.require_auth)],
    ) -> dict:
        """Return if certain model is ready, on latest version"""
        latest = self._latest(name)

        if not await self._is_ready(latest["application"], _claims):
            raise HTTPException(503, "one or more models not ready")
        return {"ready": True}

    @api.post("/models/{name}/infer")
    async def model_infer(
        self,
        name: str,
        payload: dict,
        _claims: Annotated[dict, Depends(Auth.require_auth)],
    ):
        m = self._latest(name)
        handle = self._handle(m["app"])
        return await handle.options(method_name="infer").remote(payload, _claims)


# ---------------------------------------------------------------------------
# Build methods for ServeConfigV2
# ---------------------------------------------------------------------------


def build_gateway(args: dict) -> serve.Application:
    """Return Gateway Application to Ray Cluster"""
    return Gateway.bind(args["models"])


def build(args: dict) -> serve.Application:
    """Return GenericServe Application to Ray Cluster"""
    return GenericServe.bind(args)
