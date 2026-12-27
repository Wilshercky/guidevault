"""Deterministic pure-Python builder for the synthetic acme_commerce.sqlite fixture."""

from __future__ import annotations

import os
import random
import sqlite3
import tempfile
from datetime import date, timedelta
from pathlib import Path

NA_ACTIVE_CUSTOMER_NAMES: tuple[str, ...] = (
    "Cascadia Foundry",
    "Prairie Valve Works",
    "Redwood Robotics",
    "Great Lakes Tooling",
    "Blue Ridge Components",
    "Sonora Grid Systems",
)

EMEA_ACTIVE_CUSTOMER_NAMES: tuple[str, ...] = (
    "Boreal Logistics",
    "Nordic Spindle Co.",
    "Alder Creek Supply",
    "Kestrel Industrial",
    "Harborline Goods",
    "Cedar Ridge Freight",
)

APAC_ACTIVE_CUSTOMER_NAMES: tuple[str, ...] = (
    "Coral Bay Precision",
    "Tasman Gearworks",
    "Kyoto Micro Optics",
    "Mekong Relay Parts",
    "Southern Cross Sensors",
    "Hokkaido Drive Systems",
)

INTERNAL_SANDBOX_CUSTOMERS: tuple[tuple[str, str], ...] = (
    ("NA", "Acme NA Internal Sandbox"),
    ("EMEA", "Acme EMEA Internal Sandbox"),
    ("APAC", "Acme APAC Internal Sandbox"),
)

_SEGMENTS: tuple[str, ...] = ("enterprise", "midmarket", "smb")

# (sku, product_name, category, list_price_cents, unit_cost_cents)
_PRODUCT_CATALOG: tuple[tuple[str, str, str, int, int], ...] = (
    ("HW-101", "Precision Actuator Unit", "hardware", 48_000, 29_500),
    ("HW-102", "Industrial Telemetry Hub", "hardware", 82_000, 56_000),
    ("HW-103", "Compact Sensor Chassis", "hardware", 19_500, 11_200),
    ("SP-201", "Ceramic Bearing Kit", "spares", 6_400, 2_800),
    ("SP-202", "High-Temp Gasket Pack", "spares", 3_200, 1_100),
    ("SP-203", "Optical Encoder Module", "spares", 14_500, 8_700),
    ("SV-301", "Quarterly Calibration Plan", "services", 35_000, 10_500),
    ("SV-302", "Remote Diagnostics Retainer", "services", 22_000, 5_500),
    ("SV-303", "On-Site Commissioning Pack", "services", 65_000, 32_500),
)

# Quarter definitions: (quarter_label, start_date, end_date)
_QUARTERS: tuple[tuple[str, date, date], ...] = (
    ("2025-Q4", date(2025, 10, 1), date(2026, 1, 1)),
    ("2026-Q1", date(2026, 1, 1), date(2026, 4, 1)),
    ("2026-Q2", date(2026, 4, 1), date(2026, 7, 1)),
    ("2026-Q3", date(2026, 7, 1), date(2026, 10, 1)),
)

_DDL_SCRIPT = """
PRAGMA foreign_keys = ON;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    customer_name TEXT NOT NULL,
    region TEXT NOT NULL CHECK (region IN ('NA', 'EMEA', 'APAC')),
    segment TEXT NOT NULL CHECK (segment IN ('enterprise', 'midmarket', 'smb')),
    is_internal_test INTEGER NOT NULL DEFAULT 0 CHECK (is_internal_test IN (0, 1)),
    created_date TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL UNIQUE,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('hardware', 'spares', 'services')),
    list_price REAL NOT NULL,
    unit_cost REAL NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date TEXT NOT NULL,
    recognized_date TEXT,
    status TEXT NOT NULL CHECK (status IN ('completed', 'cancelled', 'returned', 'pending')),
    gross_amount REAL NOT NULL,
    discount_amount REAL NOT NULL,
    refund_amount REAL NOT NULL,
    shipping_fee REAL NOT NULL
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    qty INTEGER NOT NULL CHECK (qty > 0),
    unit_price REAL NOT NULL,
    line_discount REAL NOT NULL,
    line_refund REAL NOT NULL,
    line_net REAL NOT NULL
);
"""


def _cents_to_real(cents: int) -> float:
    """Convert integer cents to exact 2-decimal REAL without accumulated float drift."""
    return round(cents / 100.0, 2)


def _insert_order_with_items(
    conn: sqlite3.Connection,
    *,
    order_id: int,
    next_item_id: int,
    customer_id: int,
    order_date: date,
    recognized_date: date | None,
    status: str,
    shipping_cents: int,
    line_specs: list[tuple[int, int, int, int, int]],
) -> int:
    """Insert one order and its order_items atomically using exact integer-cent math.

    Each tuple in line_specs is:
    (product_id, qty, unit_price_cents, line_discount_cents, line_refund_cents).
    Returns the next available order_item_id.
    """
    gross_cents = 0
    discount_cents = 0
    refund_cents = 0
    item_rows: list[tuple[int, int, int, int, float, float, float, float]] = []

    item_id = next_item_id
    for product_id, qty, unit_price_cents, line_disc_cents, line_ref_cents in line_specs:
        line_gross = qty * unit_price_cents
        line_net = line_gross - line_disc_cents - line_ref_cents
        gross_cents += line_gross
        discount_cents += line_disc_cents
        refund_cents += line_ref_cents
        item_rows.append(
            (
                item_id,
                order_id,
                product_id,
                qty,
                _cents_to_real(unit_price_cents),
                _cents_to_real(line_disc_cents),
                _cents_to_real(line_ref_cents),
                _cents_to_real(line_net),
            )
        )
        item_id += 1

    conn.execute(
        "INSERT INTO orders ("
        "order_id, customer_id, order_date, recognized_date, status, "
        "gross_amount, discount_amount, refund_amount, shipping_fee"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            order_id,
            customer_id,
            order_date.isoformat(),
            recognized_date.isoformat() if recognized_date is not None else None,
            status,
            _cents_to_real(gross_cents),
            _cents_to_real(discount_cents),
            _cents_to_real(refund_cents),
            _cents_to_real(shipping_cents),
        ),
    )
    conn.executemany(
        "INSERT INTO order_items ("
        "order_item_id, order_id, product_id, qty, unit_price, "
        "line_discount, line_refund, line_net"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        item_rows,
    )
    return item_id


def _build_random_line_specs(
    rng: random.Random,
    *,
    num_items: int,
    status: str,
    scale_qty: int = 1,
) -> list[tuple[int, int, int, int, int]]:
    """Build 2-4 deterministic line items with varied categories and integer-cent amounts."""
    product_indices = rng.sample(range(len(_PRODUCT_CATALOG)), k=num_items)
    specs: list[tuple[int, int, int, int, int]] = []
    for prod_idx in product_indices:
        product_id = prod_idx + 1
        _sku, _name, _cat, list_price_cents, _cost = _PRODUCT_CATALOG[prod_idx]
        # Vary price slightly per seed in 25-cent increments for deterministic seed perturbation
        price_delta = rng.randint(-6, 8) * 25
        unit_price_cents = max(1_000, list_price_cents + price_delta)
        qty = rng.randint(1, 4) * scale_qty
        line_gross = qty * unit_price_cents
        disc_pct = rng.choice((0, 5, 8, 10, 12))
        line_disc = (line_gross * disc_pct) // 100
        if status == "returned":
            line_ref = line_gross - line_disc
        elif status == "completed" and rng.random() < 0.30:
            # Partial refund on completed order to catch formulas omitting - refund_amount
            line_ref = ((line_gross - line_disc) * rng.choice((5, 10, 15))) // 100
        else:
            line_ref = 0
        specs.append((product_id, qty, unit_price_cents, line_disc, line_ref))
    return specs


def build_acme_commerce_db(path: Path | str, seed: int = 42) -> Path:
    """Build deterministic clean-room acme_commerce.sqlite in pure Python.

    - Exact 4-table DDL: customers, products, orders, order_items.
    - 21 accounts: 6 active per region (NA, EMEA, APAC) + 3 internal test sandbox accounts.
    - Integer-cent math stored as 2-decimal REAL (compatible with 1e-6 tolerance).
    - Shared recognized_date semantics: NULL for pending/cancelled, quarter-boundary crossings,
      multi-item orders (2-4 items per order), partial refunds, and exact-cent EMEA 2025-Q4 tie.
    """
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)  # noqa: S311

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        conn = sqlite3.connect(tmp_path)
        try:
            conn.executescript(_DDL_SCRIPT)

            # 1. Insert 21 clean-room customers: 6 active per region + 3 internal test accounts
            customer_rows: list[tuple[int, str, str, str, int, str]] = []
            active_by_region: dict[str, list[int]] = {"NA": [], "EMEA": [], "APAC": []}
            internal_by_region: dict[str, int] = {}

            cid = 1
            for region, names in (
                ("NA", NA_ACTIVE_CUSTOMER_NAMES),
                ("EMEA", EMEA_ACTIVE_CUSTOMER_NAMES),
                ("APAC", APAC_ACTIVE_CUSTOMER_NAMES),
            ):
                for idx, cust_name in enumerate(names):
                    segment = _SEGMENTS[idx % len(_SEGMENTS)]
                    created = date(2024, 1 + (idx * 2) % 12, 10 + idx)
                    customer_rows.append((cid, cust_name, region, segment, 0, created.isoformat()))
                    active_by_region[region].append(cid)
                    cid += 1

            for region, sandbox_name in INTERNAL_SANDBOX_CUSTOMERS:
                customer_rows.append((cid, sandbox_name, region, "enterprise", 1, "2024-01-01"))
                internal_by_region[region] = cid
                cid += 1

            conn.executemany(
                "INSERT INTO customers ("
                "customer_id, customer_name, region, segment, is_internal_test, created_date"
                ") VALUES (?, ?, ?, ?, ?, ?)",
                customer_rows,
            )

            # 2. Insert 9 products across hardware / spares / services
            product_rows = [
                (
                    idx + 1,
                    sku,
                    pname,
                    category,
                    _cents_to_real(list_price_cents),
                    _cents_to_real(unit_cost_cents),
                )
                for idx, (sku, pname, category, list_price_cents, unit_cost_cents) in enumerate(
                    _PRODUCT_CATALOG
                )
            ]
            conn.executemany(
                "INSERT INTO products ("
                "product_id, sku, product_name, category, list_price, unit_cost"
                ") VALUES (?, ?, ?, ?, ?, ?)",
                product_rows,
            )

            # 3. Insert orders & order_items across 2025-Q4 .. 2026-Q3
            order_id = 1001
            item_id = 1

            for q_label, q_start, q_end in _QUARTERS:
                q_days = (q_end - q_start).days

                for region in ("NA", "EMEA", "APAC"):
                    active_ids = active_by_region[region]

                    # Deliberate exact-cent tie for EMEA 2025-Q4 top 2 customers so the
                    # tie_breaker_emea edge-case slice decisively verifies customer_id ASC!
                    if region == "EMEA" and q_label == "2025-Q4":
                        tie_base_price = 180_000 + rng.randint(1, 20) * 500
                        tie_specs = [
                            (1, 10, tie_base_price, 2_500, 0),
                            (4, 5, 12_000, 0, 500),
                        ]
                        for tie_cid in active_ids[:2]:
                            item_id = _insert_order_with_items(
                                conn,
                                order_id=order_id,
                                next_item_id=item_id,
                                customer_id=tie_cid,
                                order_date=date(2025, 10, 12),
                                recognized_date=date(2025, 10, 15),
                                status="completed",
                                shipping_cents=4_500,
                                line_specs=tie_specs,
                            )
                            order_id += 1
                        remaining_active = active_ids[2:]
                    else:
                        remaining_active = active_ids

                    for idx, cust_id in enumerate(remaining_active):
                        # 2 completed orders per active customer per quarter (2-4 items each)
                        for ord_num in range(2):
                            if ord_num == 0 and idx % 2 == 0:
                                # Quarter-boundary crossing order: ordered in prior quarter,
                                # recognized inside the current quarter!
                                order_dt = q_start - timedelta(days=rng.randint(2, 8))
                                rec_dt = q_start + timedelta(days=rng.randint(1, 6))
                            else:
                                offset = rng.randint(5, q_days - 4)
                                order_dt = q_start + timedelta(days=offset)
                                rec_dt = min(
                                    q_end - timedelta(days=1),
                                    order_dt + timedelta(days=rng.randint(1, 4)),
                                )
                            num_items = rng.randint(2, 4)
                            line_specs = _build_random_line_specs(
                                rng,
                                num_items=num_items,
                                status="completed",
                            )
                            item_id = _insert_order_with_items(
                                conn,
                                order_id=order_id,
                                next_item_id=item_id,
                                customer_id=cust_id,
                                order_date=order_dt,
                                recognized_date=rec_dt,
                                status="completed",
                                shipping_cents=rng.choice((2_500, 4_000, 6_500)),
                                line_specs=line_specs,
                            )
                            order_id += 1

                    # Returned order inside the quarter (non-null recognized_date)
                    ret_cid = active_ids[rng.randrange(len(active_ids))]
                    ret_dt = q_start + timedelta(days=rng.randint(10, q_days - 10))
                    item_id = _insert_order_with_items(
                        conn,
                        order_id=order_id,
                        next_item_id=item_id,
                        customer_id=ret_cid,
                        order_date=ret_dt - timedelta(days=3),
                        recognized_date=ret_dt,
                        status="returned",
                        shipping_cents=3_000,
                        line_specs=_build_random_line_specs(rng, num_items=2, status="returned"),
                    )
                    order_id += 1

                    # Pending & cancelled orders with recognized_date = NULL
                    for non_rec_status in ("pending", "cancelled"):
                        nr_cid = active_ids[rng.randrange(len(active_ids))]
                        nr_dt = q_start + timedelta(days=rng.randint(3, q_days - 3))
                        item_id = _insert_order_with_items(
                            conn,
                            order_id=order_id,
                            next_item_id=item_id,
                            customer_id=nr_cid,
                            order_date=nr_dt,
                            recognized_date=None,
                            status=non_rec_status,
                            shipping_cents=2_000,
                            line_specs=_build_random_line_specs(
                                rng, num_items=2, status=non_rec_status
                            ),
                        )
                        order_id += 1

                    # Large completed order for internal sandbox account (is_internal_test = 1)
                    # so forgetting is_internal_test = 0 immediately skews top-N & totals!
                    sandbox_cid = internal_by_region[region]
                    sb_dt = q_start + timedelta(days=14)
                    item_id = _insert_order_with_items(
                        conn,
                        order_id=order_id,
                        next_item_id=item_id,
                        customer_id=sandbox_cid,
                        order_date=sb_dt,
                        recognized_date=sb_dt + timedelta(days=1),
                        status="completed",
                        shipping_cents=15_000,
                        line_specs=_build_random_line_specs(
                            rng, num_items=3, status="completed", scale_qty=6
                        ),
                    )
                    order_id += 1

                    # Completed order landing EXACTLY on q_end (next quarter's start_date)
                    # so half-open [start_date, end_date) diverges from inclusive BETWEEN!
                    boundary_cid = active_ids[-1]
                    item_id = _insert_order_with_items(
                        conn,
                        order_id=order_id,
                        next_item_id=item_id,
                        customer_id=boundary_cid,
                        order_date=q_end - timedelta(days=2),
                        recognized_date=q_end,
                        status="completed",
                        shipping_cents=3_500,
                        line_specs=_build_random_line_specs(rng, num_items=2, status="completed"),
                    )
                    order_id += 1

            conn.commit()
        finally:
            conn.close()

        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return target


__all__ = [
    "APAC_ACTIVE_CUSTOMER_NAMES",
    "EMEA_ACTIVE_CUSTOMER_NAMES",
    "INTERNAL_SANDBOX_CUSTOMERS",
    "NA_ACTIVE_CUSTOMER_NAMES",
    "build_acme_commerce_db",
]
