import pytest
from fastapi.testclient import TestClient

from nudge_analytics.api import create_app


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(tmp_path))


def _upload(client, csv, name="retail.csv"):
    r = client.post("/datasets", files={"file": (name, csv, "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["data"]


def test_health(client):
    r = client.get("/health").json()
    assert r["success"] and r["data"]["status"] == "ok"


def test_full_flow(client, retail_csv):
    up = _upload(client, retail_csv)
    assert up["rows"] > 10000 and up["suggestedMapping"]["customerId"] == "Customer ID" and len(up["preview"]) == 5

    # tasks are blocked until the mapping is confirmed
    r = client.get(f"/datasets/{up['id']}/capabilities")
    assert r.status_code == 409 and r.json()["success"] is False

    r = client.put(f"/datasets/{up['id']}/mapping", json={"mapping": up["suggestedMapping"]})
    body = r.json()
    assert r.status_code == 200 and body["success"]
    caps = {c["task"]: c["status"] for c in body["data"]["capabilities"]}
    assert caps == {"churn": "available", "forecast": "available", "anomaly": "available"}
    assert body["data"]["profile"]["revenueDerived"] is True
    issues = {i["key"]: i for i in body["data"]["issues"]}
    assert issues["exact_duplicates"]["rows"] == 60

    f = client.post(f"/datasets/{up['id']}/tasks/forecast", json={"metric": "revenue", "horizon": 7}).json()
    assert f["success"] and len([x for x in f["data"]["rows"] if x["kind"] == "forecast"]) == 7
    a = client.post(f"/datasets/{up['id']}/tasks/anomaly", json={}).json()
    assert a["success"] and a["data"]["daily"]["anomalies"]
    c = client.post(f"/datasets/{up['id']}/tasks/churn", json={"topN": 5}).json()
    assert c["success"] and len(c["data"]["scoring"]["customers"]) == 5


def test_cleaning_toggle_changes_results(client, retail_csv):
    up = _upload(client, retail_csv)
    client.put(f"/datasets/{up['id']}/mapping", json={"mapping": up["suggestedMapping"]})
    r = client.put(f"/datasets/{up['id']}/cleaning", json={"exclude_exact_duplicates": False}).json()
    assert r["success"] and r["data"]["cleaning"]["exclude_exact_duplicates"] is False
    assert client.get(f"/datasets/{up['id']}").json()["data"]["cleaning"]["exclude_exact_duplicates"] is False


def test_churn_unavailable_without_customer_column(client, retail_csv):
    up = _upload(client, retail_csv)
    mapping = {**up["suggestedMapping"], "customerId": ""}
    body = client.put(f"/datasets/{up['id']}/mapping", json={"mapping": mapping}).json()
    caps = {c["task"]: c for c in body["data"]["capabilities"]}
    assert caps["churn"]["status"] == "unavailable" and caps["churn"]["missingRoles"] == ["customerId"]
    r = client.post(f"/datasets/{up['id']}/tasks/churn", json={})
    assert r.status_code == 422 and "Customer ID" in r.json()["message"]


def test_errors_use_the_envelope(client, retail_csv):
    r = client.get("/datasets/doesnotexist")
    assert r.status_code == 404 and r.json() == {"success": False, "data": None, "message": "Dataset not found."}
    up = _upload(client, retail_csv)
    bad = client.put(f"/datasets/{up['id']}/mapping", json={"mapping": {"date": "InvoiceDate"}})
    assert bad.status_code == 422 and not bad.json()["success"]
    bad2 = client.post(f"/datasets/{up['id']}/tasks/forecast", json={"horizon": 999})
    assert bad2.status_code == 422 and not bad2.json()["success"]
    assert client.post("/datasets", files={"file": ("x.pdf", b"abc", "application/pdf")}).status_code == 422
    assert client.get("/datasets/../etc").status_code in (404, 422)


def test_raw_upload_is_stored_unchanged(client, retail_csv, tmp_path):
    up = _upload(client, retail_csv)
    stored = (tmp_path / up["id"] / "raw.csv").read_bytes()
    assert stored == retail_csv
    client.put(f"/datasets/{up['id']}/mapping", json={"mapping": up["suggestedMapping"]})
    assert (tmp_path / up["id"] / "raw.csv").read_bytes() == retail_csv


def test_xlsx_upload_stacks_sheets(client, retail, tmp_path):
    import io
    import pandas as pd
    df = retail[0].head(400)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.iloc[:200].to_excel(xw, sheet_name="Year 1", index=False)
        df.iloc[200:].to_excel(xw, sheet_name="Year 2", index=False)
    up = _upload(client, buf.getvalue(), "retail.xlsx")
    assert up["rows"] == 400
