"""Instance loader for Airline Crew-Pairing Problem."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import numpy as np

# Time formats
TIME_FMT = "%m/%d/%Y %H:%M"
TOKEN_DATE_FMT = "%Y-%m-%d"

@dataclass(frozen=True)
class FlightLeg:
    """A single flight leg."""
    flt: str
    dep_dt: datetime
    arr_dt: datetime
    dep_stn: str
    arr_stn: str
    
    @property
    def token(self) -> str:
        return f"{self.flt}_{self.dep_dt.strftime(TOKEN_DATE_FMT)}"
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array for efficient processing."""
        return np.array([
            self.dep_dt.timestamp(),
            self.arr_dt.timestamp(),
            hash(self.dep_stn) % 1000,  # station as numeric
            hash(self.arr_stn) % 1000,
            (self.arr_dt - self.dep_dt).total_seconds() / 3600.0  # block hours
        ])

@dataclass
class Instance:
    """Parsed airline instance."""
    legs: Dict[str, FlightLeg]
    duty_cost_per_hour: float
    paring_cost_per_hour: float
    legs_array: np.ndarray  # structured array for fast access
    leg_tokens: List[str]  # ordered list of tokens


class GetData:
    """Load crew pairing instances from CSV files."""
    
    def __init__(self, instance_files: List[str] | str):
        """
        Args:
            instance_files: Path(s) to CSV instance file(s)
        """
        if isinstance(instance_files, str):
            instance_files = [instance_files]
        self.instance_files = instance_files
    
    def _parse_datetime(self, date_str: str, time_str: str) -> datetime:
        """Convert date+time strings to datetime."""
        return datetime.strptime(f"{date_str.strip()} {time_str.strip()}", TIME_FMT)
    
    def _read_instance(self, file_path: str) -> Instance:
        """Read a single CSV instance file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Instance file not found: {path}")
        
        legs: Dict[str, FlightLeg] = {}
        prev_duty_rate: float | None = None
        prev_paring_rate: float | None = None
        
        with path.open(newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            
            for row in reader:
                leg = FlightLeg(
                    flt=row["FltNum"].strip(),
                    dep_dt=self._parse_datetime(row["DptrDate"], row["DptrTime"]),
                    arr_dt=self._parse_datetime(row["ArrvDate"], row["ArrvTime"]),
                    dep_stn=row["DptrStn"].strip(),
                    arr_stn=row["ArrvStn"].strip(),
                )
                
                if leg.token in legs:
                    raise ValueError(f"Duplicate leg token {leg.token}")
                legs[leg.token] = leg
                
                # Pay rates (forward fill)
                duty_raw = row.get("DutyCostPerHour", "").strip()
                paring_raw = row.get("ParingCostPerHour", "").strip()
                if duty_raw:
                    prev_duty_rate = float(duty_raw)
                if paring_raw:
                    prev_paring_rate = float(paring_raw)
        
        if prev_duty_rate is None or prev_paring_rate is None:
            raise ValueError("Missing pay rates in instance file")
        
        # Create structured array for efficient access
        leg_tokens = sorted(legs.keys(), key=lambda t: legs[t].dep_dt)
        legs_array = np.array([legs[tok].to_array() for tok in leg_tokens])
        
        return Instance(
            legs=legs,
            duty_cost_per_hour=prev_duty_rate,
            paring_cost_per_hour=prev_paring_rate,
            legs_array=legs_array,
            leg_tokens=leg_tokens
        )
    
    def generate_instances(self) -> List[Instance]:
        """Load all instances."""
        return [self._read_instance(f) for f in self.instance_files]