"""Apply the frozen refinements and keep model outputs aligned to query row IDs."""
import math
from pathlib import Path

from .demand_upgrade import refine_demand
from .dispatch_upgrade import plan_dispatch
from .risk_upgrade import refine_risk


def static_root(test, explicit=None):
    for candidate in (explicit, Path(test), Path(test).parent, Path(__file__).parent/"reference"):
        if candidate is not None:
            folder=Path(candidate)
            if all((folder/name).is_file() for name in ("calendar.csv","feeders.csv")):
                return folder
    raise FileNotFoundError("The feeder catalog and calendar are required for inference")


def align(native, refined, fields):
    rows = {str(r["row_id"]): r for r in refined}
    if len(rows)!=len(native) or len(rows)!=len(refined):
        raise ValueError("Inconsistent or duplicate prediction row IDs")
    result=[]
    for r in native:
        values={f:float(rows[str(r["row_id"])][f]) for f in fields}
        if any(not math.isfinite(v) or v<0 for v in values.values()):
            raise ValueError("Predicted values must be finite and nonnegative")
        for f in ("shed","trip_flag"):
            if f in values:
                if values[f] not in (0,1):
                    raise ValueError("Expected a binary prediction")
                values[f]=int(values[f])
        if values.get("trip_prob",0)>1:
            raise ValueError("Trip probability exceeds one")
        result.append({"row_id":r["row_id"],**values})
    return result


def forecast_and_plan(test, static, model, a, b):
    test=Path(test)
    static=static_root(test,static)
    risk=align(a,refine_risk(test,static,model,a),("trip_prob","trip_flag"))
    demand=align(b,refine_demand(test,static,model,b),("demand_mw",))
    schedule=align(b,plan_dispatch(test,static,model,demand),("shed",))
    return risk,demand,schedule
