"""
Definitions for the 9 test cases (C1-C9) for the AAT1 NACA 0012 CFD solver.
"""

from dataclasses import dataclass
from typing import Dict

@dataclass
class CaseDefinition:
    case_id: str
    mach: float
    alpha_deg: float
    U_inf: float
    u_inf: float
    v_inf: float
    Re_c: float

ALL_CASES: Dict[str, CaseDefinition] = {
    "C1": CaseDefinition(case_id="C1", mach=0.10, alpha_deg=0.0, U_inf=34.029, u_inf=34.029, v_inf=0.000, Re_c=2.330e5),
    "C2": CaseDefinition(case_id="C2", mach=0.10, alpha_deg=5.0, U_inf=34.029, u_inf=33.900, v_inf=2.966, Re_c=2.330e5),
    "C3": CaseDefinition(case_id="C3", mach=0.10, alpha_deg=10.0, U_inf=34.029, u_inf=33.512, v_inf=5.909, Re_c=2.330e5),
    "C4": CaseDefinition(case_id="C4", mach=0.20, alpha_deg=0.0, U_inf=68.058, u_inf=68.058, v_inf=0.000, Re_c=4.659e5),
    "C5": CaseDefinition(case_id="C5", mach=0.20, alpha_deg=5.0, U_inf=68.058, u_inf=67.799, v_inf=5.932, Re_c=4.659e5),
    "C6": CaseDefinition(case_id="C6", mach=0.20, alpha_deg=10.0, U_inf=68.058, u_inf=67.024, v_inf=11.818, Re_c=4.659e5),
    "C7": CaseDefinition(case_id="C7", mach=0.30, alpha_deg=0.0, U_inf=102.088, u_inf=102.088, v_inf=0.000, Re_c=6.989e5),
    "C8": CaseDefinition(case_id="C8", mach=0.30, alpha_deg=5.0, U_inf=102.088, u_inf=101.699, v_inf=8.898, Re_c=6.989e5),
    "C9": CaseDefinition(case_id="C9", mach=0.30, alpha_deg=10.0, U_inf=102.088, u_inf=100.537, v_inf=17.727, Re_c=6.989e5),
}

def get_case(case_id: str) -> CaseDefinition:
    """
    Get the CaseDefinition for a given case_id.
    """
    if case_id not in ALL_CASES:
        raise ValueError(f"Unknown case_id: {case_id}")
    return ALL_CASES[case_id]

def get_result_dir_name(case_id: str) -> str:
    """
    Generate the result directory name for a given case_id.
    E.g., C1_M0p10_A0, C2_M0p10_A5
    """
    case = get_case(case_id)
    mach_str = f"M{case.mach:.2f}".replace('.', 'p')
    alpha_str = f"A{int(case.alpha_deg)}"
    return f"{case.case_id}_{mach_str}_{alpha_str}"
