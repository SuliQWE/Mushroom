from fastapi import FastAPI
import uvicorn
from api.predict import mushroom_router


grip_app = FastAPI()
grip_app.include_router(mushroom_router)


if __name__ == "__main__":
    uvicorn.run(grip_app, host="127.0.0.1", port=8000)
