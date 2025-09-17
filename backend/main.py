from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Optional
import pulp
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Allow frontend calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------- Data Models -----------

class Vehicle(BaseModel):
    id: str
    capacity_weight: float
    capacity_volume: float
    sections: List[str]

class Load(BaseModel):
    id: str
    weight: float
    volume: float
    allowed_sections: List[str]
    value: Optional[float] = 1.0  # default if not given

class OptimizationRequest(BaseModel):
    objective: Optional[str] = "maximize_loads"
    vehicle: Vehicle
    loads: List[Load]

# ----------- Optimization Endpoint -----------

@app.post("/optimize")
def optimize(req: OptimizationRequest):
    vehicle = req.vehicle
    loads = req.loads
    objective_type = req.objective

    # Create LP problem
    prob = pulp.LpProblem("LoadAssignment", pulp.LpMaximize)

    # Decision variables: x[load, section] = 1 if assigned
    x = pulp.LpVariable.dicts(
        "assign",
        ((l.id, s) for l in loads for s in vehicle.sections),
        cat="Binary"
    )

    # Choose Objective
    if objective_type == "maximize_weight":
        prob += pulp.lpSum([l.weight * x[(l.id, s)] for l in loads for s in vehicle.sections])
    elif objective_type == "maximize_volume":
        prob += pulp.lpSum([l.volume * x[(l.id, s)] for l in loads for s in vehicle.sections])
    elif objective_type == "maximize_value":
        prob += pulp.lpSum([l.value * x[(l.id, s)] for l in loads for s in vehicle.sections])
    else:  # default: maximize number of loads
        prob += pulp.lpSum([x[(l.id, s)] for l in loads for s in vehicle.sections])

    # Each load assigned at most once
    for l in loads:
        prob += pulp.lpSum([x[(l.id, s)] for s in vehicle.sections]) <= 1

    # Capacity constraints
    for s in vehicle.sections:
        prob += pulp.lpSum([l.weight * x[(l.id, s)] for l in loads]) <= vehicle.capacity_weight
        prob += pulp.lpSum([l.volume * x[(l.id, s)] for l in loads]) <= vehicle.capacity_volume

    # Section restrictions
    for l in loads:
        for s in vehicle.sections:
            if s not in l.allowed_sections:
                prob += x[(l.id, s)] == 0

    # Solve
    prob.solve()

    assignments: Dict[str, List[Dict]] = {s: [] for s in vehicle.sections}
    for l in loads:
        for s in vehicle.sections:
            if pulp.value(x[(l.id, s)]) == 1:
                assignments[s].append({
                    "id": l.id,
                    "weight": l.weight,
                    "volume": l.volume,
                    "value": l.value
                })

    return {
        "status": pulp.LpStatus[prob.status],
        "objective_type": objective_type,
        "objective_value": float(pulp.value(prob.objective)),
        "assignments": assignments
    }
