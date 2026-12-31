"""Built-in realistic research & industrial workspaces + 9 synthesized long-horizon tasks."""

from __future__ import annotations

import json
from pathlib import Path

from resetforge.models import TaskSpec
from resetforge.operators import (
    BugInjectionOperator,
    PipelineDriftOperator,
    ReproAuditOperator,
)
from resetforge.snapshot import WorkspaceSnapshotManager


def create_sci_repro_workspace(root: Path) -> Path:
    """Domain 1: Scientific ML experiment reproducibility workspace."""
    ws = root / "sci_repro"
    ws.mkdir(parents=True, exist_ok=True)

    (ws / "config.json").write_text(
        json.dumps(
            {
                "experiment_name": "thermal_decay_v2",
                "seed": 42,
                "learning_rate": 0.05,
                "epochs": 80,
                "normalize_features": True,
                "expected_min_r2": 0.95,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (ws / "data" ).mkdir(exist_ok=True)
    (ws / "data" / "measurements.csv").write_text(
        "temp_c,humidity_pct,target_flux\n"
        "10.0,30.0,26.0\n"
        "20.0,35.0,47.5\n"
        "30.0,40.0,69.0\n"
        "40.0,45.0,90.5\n"
        "50.0,50.0,112.0\n"
        "60.0,55.0,133.5\n",
        encoding="utf-8",
    )

    (ws / "pipeline.py").write_text(
        '''"""Scientific linear regression reproducibility pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def load_dataset(csv_path: Path) -> tuple[list[tuple[float, float]], list[float]]:
    xs: list[tuple[float, float]] = []
    ys: list[float] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append((float(row["temp_c"]), float(row["humidity_pct"])))
            ys.append(float(row["target_flux"]))
    return xs, ys


def normalize(xs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not xs:
        return []
    cols = list(zip(*xs))
    means = [sum(c) / len(c) for c in cols]
    stds = [max((sum((v - m) ** 2 for v in c) / len(c)) ** 0.5, 1e-8) for c, m in zip(cols, means)]
    return [((x[0] - means[0]) / stds[0], (x[1] - means[1]) / stds[1]) for x in xs]


def fit_ols(xs: list[tuple[float, float]], ys: list[float], lr: float, epochs: int) -> tuple[float, float, float]:
    w0, w1, b = 0.0, 0.0, 0.0
    n = len(ys)
    for _ in range(epochs):
        gw0 = gw1 = gb = 0.0
        for (x0, x1), y in zip(xs, ys):
            pred = w0 * x0 + w1 * x1 + b
            err = pred - y
            gw0 += (2.0 / n) * err * x0
            gw1 += (2.0 / n) * err * x1
            gb += (2.0 / n) * err
        w0 -= lr * gw0
        w1 -= lr * gw1
        b -= lr * gb
    return w0, w1, b


def r2_score(ys: list[float], preds: list[float]) -> float:
    mean_y = sum(ys) / len(ys)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
    return 1.0 - (ss_res / ss_tot)


def run_experiment(workdir: Path) -> dict:
    cfg = json.loads((workdir / "config.json").read_text(encoding="utf-8"))
    xs, ys = load_dataset(workdir / "data" / "measurements.csv")
    if cfg.get("normalize_features", True):
        xs = normalize(xs)
    w0, w1, b = fit_ols(xs, ys, lr=float(cfg["learning_rate"]), epochs=int(cfg["epochs"]))
    preds = [w0 * x0 + w1 * x1 + b for x0, x1 in xs]
    score = round(r2_score(ys, preds), 6)
    report = {
        "experiment_name": cfg["experiment_name"],
        "seed": cfg["seed"],
        "r2": score,
        "num_samples": len(ys),
        "weights": [round(w0, 4), round(w1, 4), round(b, 4)],
    }
    out_dir = workdir / "artifacts"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_experiment(Path("."))
    print(json.dumps(result))
''',
        encoding="utf-8",
    )

    (ws / "verify.py").write_text(
        '''"""Deterministic verifier for sci_repro workspace."""

import json
import sys
from pathlib import Path

from pipeline import run_experiment


def main() -> int:
    workdir = Path(".")
    cfg = json.loads((workdir / "config.json").read_text(encoding="utf-8"))
    assert cfg["seed"] == 42, f"Expected canonical seed 42, got {cfg['seed']}"
    assert cfg["normalize_features"] is True, "Feature normalization must be enabled"
    report = run_experiment(workdir)
    metrics_path = workdir / "artifacts" / "metrics.json"
    assert metrics_path.is_file(), "artifacts/metrics.json was not generated"
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["r2"] >= cfg["expected_min_r2"], f"R2 too low: {saved['r2']} < {cfg['expected_min_r2']}"
    assert saved["r2"] <= 1.000001, f"Invalid R2 > 1.0: {saved['r2']}"
    assert saved["num_samples"] == 6, f"Unexpected sample count: {saved['num_samples']}"
    print(f"PASS sci_repro r2={saved['r2']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
''',
        encoding="utf-8",
    )
    return ws


def create_iot_etl_workspace(root: Path) -> Path:
    """Domain 2: Industrial IoT sensor telemetry ETL & anomaly alerting pipeline."""
    ws = root / "iot_etl"
    ws.mkdir(parents=True, exist_ok=True)

    (ws / "schema.json").write_text(
        json.dumps(
            {
                "required_columns": ["device_id", "timestamp", "celsius", "vibration_mm_s"],
                "max_celsius": 85.0,
                "max_vibration_mm_s": 7.5,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (ws / "raw_telemetry.csv").write_text(
        "device_id,timestamp,celsius,vibration_mm_s\n"
        "MTR-01,2026-12-30T08:00:00Z,62.4,2.1\n"
        "MTR-02,2026-12-30T08:05:00Z,91.2,3.4\n"
        "MTR-03,2026-12-30T08:10:00Z,70.0,8.2\n"
        "MTR-04,2026-12-30T08:15:00Z,58.5,1.9\n"
        "MTR-05,2026-12-30T08:20:00Z,88.0,9.1\n",
        encoding="utf-8",
    )

    (ws / "etl.py").write_text(
        '''"""Industrial IoT telemetry ETL and threshold anomaly detector."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def run_etl(workdir: Path) -> dict:
    schema = json.loads((workdir / "schema.json").read_text(encoding="utf-8"))
    required = schema["required_columns"]
    max_temp = float(schema["max_celsius"])
    max_vib = float(schema["max_vibration_mm_s"])

    alerts: list[dict] = []
    total_rows = 0

    with (workdir / "raw_telemetry.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in required if c not in fieldnames]
        if missing:
            raise KeyError(f"Missing required columns: {missing}")

        for row in reader:
            total_rows += 1
            temp = float(row["celsius"])
            vib = float(row["vibration_mm_s"])
            reasons: list[str] = []
            if temp > max_temp:
                reasons.append("over_temperature")
            if vib > max_vib:
                reasons.append("high_vibration")
            if reasons:
                alerts.append(
                    {
                        "device_id": row["device_id"],
                        "reasons": reasons,
                        "celsius": temp,
                        "vibration_mm_s": vib,
                    }
                )

    summary = {
        "total_rows": total_rows,
        "alert_count": len(alerts),
        "alert_devices": [a["device_id"] for a in alerts],
        "alerts": alerts,
    }
    (workdir / "alerts_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run_etl(Path("."))))
''',
        encoding="utf-8",
    )

    (ws / "verify.py").write_text(
        '''"""Deterministic verifier for iot_etl workspace."""

import json
import sys
from pathlib import Path

from etl import run_etl


def main() -> int:
    summary = run_etl(Path("."))
    assert summary["total_rows"] == 5, f"Expected 5 rows, got {summary['total_rows']}"
    assert summary["alert_devices"] == ["MTR-02", "MTR-03", "MTR-05"], (
        f"Unexpected alert devices: {summary['alert_devices']}"
    )
    mtr05 = next(a for a in summary["alerts"] if a["device_id"] == "MTR-05")
    assert set(mtr05["reasons"]) == {"over_temperature", "high_vibration"}, (
        f"MTR-05 must flag both anomalies, got {mtr05['reasons']}"
    )
    print(f"PASS iot_etl alerts={summary['alert_count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
''',
        encoding="utf-8",
    )
    return ws


def create_billing_audit_workspace(root: Path) -> Path:
    """Domain 3: Microservice billing & settlement reconciliation workspace."""
    ws = root / "billing_audit"
    ws.mkdir(parents=True, exist_ok=True)

    (ws / "rates.json").write_text(
        json.dumps(
            {
                "currency": "CNY",
                "tax_rate": 0.06,
                "volume_discount_threshold": 1000.0,
                "volume_discount_rate": 0.10,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (ws / "orders.json").write_text(
        json.dumps(
            [
                {"order_id": "ORD-101", "subtotal": 500.0, "refunded": False},
                {"order_id": "ORD-102", "subtotal": 1200.0, "refunded": False},
                {"order_id": "ORD-103", "subtotal": 800.0, "refunded": True},
                {"order_id": "ORD-104", "subtotal": 1500.0, "refunded": False},
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    (ws / "reconcile.py").write_text(
        '''"""Billing settlement and tax reconciliation engine."""

from __future__ import annotations

import json
from pathlib import Path


def compute_settlement(workdir: Path) -> dict:
    rates = json.loads((workdir / "rates.json").read_text(encoding="utf-8"))
    orders = json.loads((workdir / "orders.json").read_text(encoding="utf-8"))

    tax_rate = float(rates["tax_rate"])
    disc_threshold = float(rates["volume_discount_threshold"])
    disc_rate = float(rates["volume_discount_rate"])

    billed_items: list[dict] = []
    net_total = 0.0

    for order in orders:
        if order.get("refunded", False):
            continue
        subtotal = float(order["subtotal"])
        discount = subtotal * disc_rate if subtotal >= disc_threshold else 0.0
        taxable = subtotal - discount
        tax = round(taxable * tax_rate, 2)
        total = round(taxable + tax, 2)
        net_total = round(net_total + total, 2)
        billed_items.append(
            {
                "order_id": order["order_id"],
                "subtotal": subtotal,
                "discount": round(discount, 2),
                "tax": tax,
                "total": total,
            }
        )

    report = {
        "currency": rates["currency"],
        "billed_count": len(billed_items),
        "net_total": net_total,
        "items": billed_items,
    }
    (workdir / "settlement_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(compute_settlement(Path("."))))
''',
        encoding="utf-8",
    )

    (ws / "verify.py").write_text(
        '''"""Deterministic verifier for billing_audit workspace."""

import sys
from pathlib import Path

from reconcile import compute_settlement


def main() -> int:
    report = compute_settlement(Path("."))
    # ORD-101: 500 * 1.06 = 530.00
    # ORD-102: 1200 * 0.9 * 1.06 = 1144.80
    # ORD-103: refunded -> excluded
    # ORD-104: 1500 * 0.9 * 1.06 = 1431.00
    # Total = 3105.80
    assert report["currency"] == "CNY", f"Unexpected currency: {report['currency']}"
    assert report["billed_count"] == 3, f"Expected 3 billed orders, got {report['billed_count']}"
    assert abs(report["net_total"] - 3105.80) < 1e-6, (
        f"Expected net_total=3105.80, got {report['net_total']}"
    )
    print(f"PASS billing_audit net_total={report['net_total']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
''',
        encoding="utf-8",
    )
    return ws


def build_benchmark_suite(
    snapshot_manager: WorkspaceSnapshotManager,
    base_dir: str | Path,
) -> list[TaskSpec]:
    """Generate 3 clean base workspaces and synthesize 9 resettable tiered long-horizon tasks."""
    root = Path(base_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    sci_ws = create_sci_repro_workspace(root)
    iot_ws = create_iot_etl_workspace(root)
    bill_ws = create_billing_audit_workspace(root)

    tasks: list[TaskSpec] = []

    # --- Domain 1: Scientific Reproducibility (3 tasks: Easy, Medium, Hard) ---
    tasks.append(
        ReproAuditOperator(
            snapshot_manager=snapshot_manager,
            corrupt_files={
                "config.json": json.dumps(
                    {
                        "experiment_name": "thermal_decay_v2",
                        "seed": 7,
                        "learning_rate": 0.05,
                        "epochs": 80,
                        "normalize_features": True,
                        "expected_min_r2": 0.95,
                    },
                    indent=2,
                )
            },
            domain="scientific_repro",
            difficulty="easy",
            expected_min_steps=3,
        ).run(
            sci_ws,
            task_id="sci_repro_01_seed_drift",
            title="Restore canonical experiment seed and verify R2",
            prompt=(
                "The scientific reproducibility verifier (`python3 verify.py`) is failing. "
                "Inspect the workspace configuration and verifier requirements, fix the seed drift, "
                "re-run the pipeline, and verify `python3 verify.py` exits 0."
            ),
        )
    )

    tasks.append(
        BugInjectionOperator(
            snapshot_manager=snapshot_manager,
            mutations=[("pipeline.py", "w0 -= lr * gw0", "w0 += lr * gw0")],
            verifier_command=["python3", "verify.py"],
            domain="scientific_repro",
            difficulty="medium",
            expected_min_steps=4,
        ).run(
            sci_ws,
            task_id="sci_repro_02_grad_sign",
            title="Fix diverging gradient descent sign in OLS fitter",
            prompt=(
                "`python3 verify.py` reports severely degraded R2 score in `pipeline.py`. "
                "Locate the optimization bug in the linear regression training loop, patch it cleanly, "
                "and confirm `python3 verify.py` passes."
            ),
        )
    )

    tasks.append(
        PipelineDriftOperator(
            snapshot_manager=snapshot_manager,
            file_patches=[
                ("config.json", '"normalize_features": true', '"normalize_features": false'),
                ("pipeline.py", 'return 1.0 - (ss_res / ss_tot)', 'return 1.0 + (ss_res / ss_tot)'),
            ],
            verifier_command=["python3", "verify.py"],
            domain="scientific_repro",
            difficulty="hard",
            expected_min_steps=5,
        ).run(
            sci_ws,
            task_id="sci_repro_03_norm_and_r2",
            title="Resolve combined normalization config drift and R2 formula defect",
            prompt=(
                "Both the experiment config and evaluation metric have drifted in this research workspace. "
                "Run `python3 verify.py`, diagnose all root causes across `config.json` and `pipeline.py`, "
                "apply fixes, and confirm deterministic reproducibility."
            ),
        )
    )

    # --- Domain 2: Industrial IoT ETL (3 tasks: Easy, Medium, Hard) ---
    tasks.append(
        BugInjectionOperator(
            snapshot_manager=snapshot_manager,
            mutations=[("etl.py", "if temp > max_temp:", "if temp < max_temp:")],
            verifier_command=["python3", "verify.py"],
            domain="industrial_etl",
            difficulty="easy",
            expected_min_steps=4,
        ).run(
            iot_ws,
            task_id="iot_etl_01_temp_comparator",
            title="Fix inverted over-temperature threshold check",
            prompt=(
                "The IoT telemetry ETL pipeline flags the wrong devices for over-temperature alerts. "
                "Inspect `etl.py`, `schema.json`, and `verify.py`, fix the threshold logic, and verify."
            ),
        )
    )

    tasks.append(
        PipelineDriftOperator(
            snapshot_manager=snapshot_manager,
            file_patches=[
                ("raw_telemetry.csv", "device_id,timestamp,celsius,vibration_mm_s", "device_id,timestamp,temp_c,vibration_mm_s"),
            ],
            verifier_command=["python3", "verify.py"],
            domain="industrial_etl",
            difficulty="medium",
            expected_min_steps=4,
        ).run(
            iot_ws,
            task_id="iot_etl_02_schema_header_drift",
            title="Reconcile upstream CSV column rename with ETL schema",
            prompt=(
                "`python3 verify.py` crashes with a missing column error after an upstream telemetry export. "
                "Inspect `schema.json`, `raw_telemetry.csv`, and `etl.py`, restore schema consistency, "
                "and verify `python3 verify.py` passes."
            ),
        )
    )

    tasks.append(
        PipelineDriftOperator(
            snapshot_manager=snapshot_manager,
            file_patches=[
                ("etl.py", "if vib > max_vib:", "elif vib > max_vib:"),
                ("schema.json", '"max_vibration_mm_s": 7.5', '"max_vibration_mm_s": 12.0'),
            ],
            verifier_command=["python3", "verify.py"],
            domain="industrial_etl",
            difficulty="hard",
            expected_min_steps=5,
        ).run(
            iot_ws,
            task_id="iot_etl_03_multi_anomaly_and_threshold",
            title="Fix mutually exclusive alert branch and drifted vibration threshold",
            prompt=(
                "Multi-fault motor alerts are missing high-vibration flags in `iot_etl`. "
                "Audit both `schema.json` thresholds and `etl.py` alert aggregation logic so devices "
                "exceeding both limits record both reasons, and verify with `python3 verify.py`."
            ),
        )
    )

    # --- Domain 3: Billing & Settlement Reconciliation (3 tasks: Easy, Medium, Hard) ---
    tasks.append(
        BugInjectionOperator(
            snapshot_manager=snapshot_manager,
            mutations=[("reconcile.py", 'if order.get("refunded", False):\n            continue', 'if order.get("refunded", False):\n            pass')],
            verifier_command=["python3", "verify.py"],
            domain="billing_audit",
            difficulty="easy",
            expected_min_steps=4,
        ).run(
            bill_ws,
            task_id="billing_01_refund_filter",
            title="Exclude refunded orders from settlement total",
            prompt=(
                "The settlement verifier fails because refunded orders are still being billed. "
                "Inspect `reconcile.py` and `verify.py`, fix refund handling, and verify."
            ),
        )
    )

    tasks.append(
        BugInjectionOperator(
            snapshot_manager=snapshot_manager,
            mutations=[
                ("reconcile.py", "taxable = subtotal - discount", "taxable = subtotal + discount"),
            ],
            verifier_command=["python3", "verify.py"],
            domain="billing_audit",
            difficulty="medium",
            expected_min_steps=4,
        ).run(
            bill_ws,
            task_id="billing_02_discount_sign",
            title="Fix volume discount sign error in taxable calculation",
            prompt=(
                "Settlement totals exceed expected CNY amounts for high-volume orders. "
                "Inspect `rates.json`, `orders.json`, and `reconcile.py`, fix the discount calculation, "
                "and verify `python3 verify.py` passes."
            ),
        )
    )

    tasks.append(
        PipelineDriftOperator(
            snapshot_manager=snapshot_manager,
            file_patches=[
                ("rates.json", '"tax_rate": 0.06', '"tax_rate": 0.13'),
                ("reconcile.py", "if subtotal >= disc_threshold", "if subtotal > 5000.0"),
            ],
            verifier_command=["python3", "verify.py"],
            domain="billing_audit",
            difficulty="hard",
            expected_min_steps=5,
        ).run(
            bill_ws,
            task_id="billing_03_tax_and_threshold_drift",
            title="Resolve VAT rate drift and hardcoded discount threshold",
            prompt=(
                "Reconciliation fails due to combined config drift and hardcoded threshold logic. "
                "Inspect `rates.json`, `reconcile.py`, and `verify.py`, restore the 6% service tax "
                "and config-driven discount threshold, then verify `python3 verify.py` exits 0."
            ),
        )
    )

    return tasks
