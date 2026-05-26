from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class EmployeeData(BaseModel):
    name: str
    experience: int
    performance_rating: float
    leadership_score: float


@app.get("/")
def home():
    return {"message": "Promotion Reasoning Engine Running"}


@app.post("/predict")
def predict(data: EmployeeData):

    result = {
        "employee": data.name,
        "promotion_recommended": True,
        "reason":
            "High performance and leadership score"
    }

    return result