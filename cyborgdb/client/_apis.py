"""The generated client's per-tag API classes, held together.

The contract tags every operation, so the generator emits one class per tag
instead of a single ``DefaultApi``. The wrapper reaches them through one object
so the sync and async clients, and every collection handle, share the same
four instances and the same ``ApiClient``."""

from types import ModuleType


class ServiceApis:
    """``collections``, ``vectors``, ``users`` and ``service``: the generated
    API classes for one ``ApiClient``. ``api_module`` is
    ``cyborgdb.openapi_client.api`` or ``cyborgdb.openapi_client_async.api``."""

    def __init__(self, api_module: ModuleType, api_client) -> None:
        self.collections = api_module.CollectionsApi(api_client)
        self.vectors = api_module.VectorsApi(api_client)
        self.users = api_module.UsersApi(api_client)
        self.service = api_module.ServiceApi(api_client)
