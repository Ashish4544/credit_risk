from pydantic import BaseModel


class CreditRiskInput(BaseModel):
    loan_amnt: float
    term: str
    grade: str
    int_rate: float
    annual_inc: float
    dti: float