"""
Pydantic request / response schemas for the FastAPI prediction endpoint.
"""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ── Valid PaySim transaction types ─────────────────────────────────────────────
TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class TransactionRequest(BaseModel):
    """Incoming transaction to score."""

    step:            int   = Field(..., ge=1,  description="Hour step (1 = 1 hour)")
    type:            TransactionType
    amount:          float = Field(..., ge=0,  description="Transaction amount (USD)")
    nameOrig:        str   = Field(...,        description="Sender account ID")
    oldbalanceOrg:   float = Field(..., ge=0,  description="Sender balance before TX")
    newbalanceOrig:  float = Field(..., ge=0,  description="Sender balance after TX")
    nameDest:        str   = Field(...,        description="Receiver account ID")
    oldbalanceDest:  float = Field(..., ge=0,  description="Receiver balance before TX")
    newbalanceDest:  float = Field(..., ge=0,  description="Receiver balance after TX")

    model_config = {"json_schema_extra": {
        "example": {
            "step":           1,
            "type":           "TRANSFER",
            "amount":         181.00,
            "nameOrig":       "C1305486145",
            "oldbalanceOrg":  181.00,
            "newbalanceOrig": 0.0,
            "nameDest":       "C553264065",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
        }
    }}


class PredictionResponse(BaseModel):
    """Model inference result."""

    fraud_probability: float = Field(..., description="Probability of fraud [0, 1]")
    is_fraud:          bool  = Field(..., description="True if transaction flagged as fraud")
    threshold:         float = Field(..., description="Decision threshold used")
    risk_level:        str   = Field(..., description="LOW | MEDIUM | HIGH | CRITICAL")


class HealthResponse(BaseModel):
    status:  str
    model:   str
    version: str
