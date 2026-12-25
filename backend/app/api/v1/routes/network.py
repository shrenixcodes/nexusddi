from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_network
from app.schemas.network import NetworkResponse

router = APIRouter()


@router.get("/network", response_model=NetworkResponse)
def interaction_network(network: NetworkResponse = Depends(get_network)) -> NetworkResponse:
    return network
