"""
TOOL 1: Leave Calculator
A real calculation tool - reads structured data (the CSV) and computes
an answer. This is fundamentally different from RAG: there's no
'retrieval' happening, just a lookup + subtraction on structured data.
"""
import pandas as pd
import os

def calculate_remaining_leave(role: str, days_taken: int) -> str:
    """
    Given a role and how many days already taken, calculates remaining
    annual leave by looking up the role's base allowance from
    role_benefits.csv and subtracting.
    """
    csv_path = os.path.join(os.path.dirname(__file__), "docs", "role_benefits.csv")
    df = pd.read_csv(csv_path)

    # find the row matching this role (case-insensitive partial match)
    match = df[df["Role"].str.lower().str.contains(role.lower())]

    if match.empty:
        available_roles = ", ".join(df["Role"].tolist())
        return f"Role '{role}' not found. Available roles: {available_roles}"

    base_days = int(match.iloc[0]["Base_Annual_Leave_Days"])
    remaining = base_days - days_taken

    return (f"[Source: role_benefits.csv] {match.iloc[0]['Role']} has a base allowance of "
            f"{base_days} annual leave days. After taking {days_taken} days, {remaining} days remain.")


if __name__ == "__main__":
    print(calculate_remaining_leave("Team Lead", 5))
    print(calculate_remaining_leave("Software Engineer", 10))
    print(calculate_remaining_leave("Astronaut", 2))  # test the not-found case
