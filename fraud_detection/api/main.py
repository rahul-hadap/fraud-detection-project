"""
FastAPI backend for the Fraud Detection System.

Start:
    uvicorn api.main:app --reload --port 8000
"""
import logging
import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add project root to path when running directly
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from api.schemas import HealthResponse, PredictionResponse, TransactionRequest
from src.predict import predict_transaction, _load_artifacts

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load model artifacts on startup."""
    logger.info("Loading model artifacts …")
    _load_artifacts()
    logger.info("Model ready ✓")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Real-time fraud scoring for digital payment transactions.\n\n"
        "Powered by LightGBM trained on the PaySim synthetic dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS (allow Streamlit on any port during development) ─────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-ms"] = f"{elapsed:.2f}"
    return response


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Fraud Detection API is running. Visit /docs for the UI."}


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health():
    """Liveness check."""
    return HealthResponse(
        status="ok",
        model="LightGBM",
        version="1.0.0",
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
    summary="Score a single payment transaction for fraud",
    responses={
        200: {"description": "Prediction result"},
        422: {"description": "Validation error"},
        500: {"description": "Model inference error"},
    },
)
async def predict(transaction: TransactionRequest):
    """
    Submit a payment transaction and receive:
    - **fraud_probability**: Model confidence [0, 1]
    - **is_fraud**: True if flagged as fraudulent
    - **threshold**: Decision boundary used
    - **risk_level**: LOW / MEDIUM / HIGH / CRITICAL
    """
    try:
        result = predict_transaction(transaction.model_dump())
        logger.info(
            "TX type=%s amount=%.2f → fraud_prob=%.4f is_fraud=%s risk=%s",
            transaction.type,
            transaction.amount,
            result["fraud_probability"],
            result["is_fraud"],
            result["risk_level"],
        )
        return PredictionResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. Run training first: {exc}",
        )
    except Exception as exc:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post(
    "/predict/batch",
    tags=["Inference"],
    summary="Score multiple transactions at once",
)
async def predict_batch(transactions: list[TransactionRequest]):
    """Score up to 1 000 transactions in a single request."""
    if len(transactions) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Batch size must be ≤ 1 000 transactions.",
        )
    results = []
    for tx in transactions:
        try:
            result = predict_transaction(tx.model_dump())
            results.append({"input": tx.model_dump(), "prediction": result})
        except Exception as exc:
            results.append({"input": tx.model_dump(), "error": str(exc)})
    return {"count": len(results), "results": results}
