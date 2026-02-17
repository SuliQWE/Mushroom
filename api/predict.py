from fastapi import APIRouter
import joblib
from pydantic import BaseModel
import pandas as pd
import numpy as np


scaler =joblib.load('rf_scaler.pkl')
model = joblib.load('rf_model.pkl')

mushroom_router = APIRouter(prefix='/predict', tags=['Mushroom'])

class MushroomPredictSchema(BaseModel):
    cap_shape: str
    cap_surface: str
    cap_color: str
    bruises: str
    odor: str
    gill_attachment: str
    gill_spacing: str
    gill_size: str
    gill_color: str
    stalk_shape: str
    stalk_root: str
    stalk_surface_above_ring: str
    stalk_surface_below_ring: str
    stalk_color_above_ring: str
    stalk_color_below_ring: str
    veil_color: str
    veil_type: str
    ring_number: str
    ring_type: str
    spore_print_color: str
    population: str
    habitat: str


columns = {
    'cap-shape': ['c', 'f', 'k', 's', 'x'],
    'cap-surface': ['g', 's', 'y'],
    'cap-color': ['c', 'e', 'g', 'n', 'p', 'r', 'u', 'w', 'y'],
    'bruises': ['t'],
    'odor': ['c', 'f', 'l', 'm', 'n', 'p', 's', 'y'],
    'gill_attachment': ['f'],
    'gill_spacing': ['w'],
    'gill_size': ['n'],
    'gill_color': ['e', 'g', 'h', 'k', 'n', 'o', 'p', 'r', 'u', 'w', 'y'],
    'stalk_shape': ['t'],
    'stalk_root': ['c', 'e', 'r'],
    'stalk_surface_above_ring': ['k', 's', 'y'],
    'stalk_surface_below_ring': ['k', 's', 'y'],
    'stalk_color_above_ring': ['c', 'e', 'g', 'n', 'o', 'p', 'w', 'y'],
    'stalk_color_below_ring': ['c', 'e', 'g', 'n', 'o', 'p', 'w', 'y'],
    'veil_color': ['o', 'w', 'y'],
    'ring_number': ['o', 't'],
    'ring_type': ['f', 'l', 'n', 'p'],
    'spore-print-color': ['h', 'k', 'n', 'o', 'r', 'u', 'w', 'y'],
    'population': ['c', 'n', 's', 'v', 'y'],
    'habitat': ['g', 'l', 'm', 'p', 'u', 'w'],
}

def func(data: dict, schema: dict) -> list:
    feature = []
    for col, item in schema.items():
        values = data.get(col.replace('-', '_'))
        for cat in item:
            feature.append(1 if values == cat else 0)
    return feature


@mushroom_router.post("/")
async def predict(mushroom: MushroomPredictSchema):
    mushroom_dict = mushroom.dict()
    feature = func(mushroom_dict, columns)
    X = np.array(feature).reshape(1, -1)
    scaled_data = scaler.transform(X)
    mush = model.predict_proba(scaled_data)[0]
    probability = float(mush[1])
    if probability > 0.5:
        mush_label = 'Yes'
    else:
        mush_label = 'No'
    return {"poisonous": mush_label,
            "probality": round(probability,2)
            }



