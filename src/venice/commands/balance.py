"""`venice balance` -- show current account balance and tier."""
from __future__ import annotations

import json
import sys

from .. import _numeric, _response_meta, auth, userconfig
from ..billing import SPEND_ORDER, fetch_balance, format_balance_breakdown, format_usd
from ..client import VeniceAPIError


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "balance",
        help="Show current spendable balance (USD + DIEM credit).",
        description=(
            "Queries /api_keys/rate_limits. Spendable balance = USD + DIEM "
            "(1 DIEM = $1 of purchasing power). Default: prints combined "
            "total '$X.XX USD' to stdout. --json for raw, --verbose for "
            "tier + breakdown + epoch. --min sets a floor: exits 1 if total "
            "is below it or unknown (script-friendly)."
        ),
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Dump raw {USD, DIEM, tier, next_epoch, key_expires} to stdout.",
    )
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print a human-readable multi-line summary.",
    )
    p.add_argument(
        "--min",
        type=_numeric.finite_float,
        default=None,
        metavar="USD",
        help="Exit 1 if balance is below this USD threshold or unknown. Config-backable "
             "via defaults.balance.min -- note that makes it an EXIT CODE a "
             "standing config can change; an explicit --min still wins.",
    )
    p.set_defaults(handler=_run)


def _run(args) -> int:
    # #57 Class D: `balance` had no config access at all. Only `--min` is
    # config-backable -- it is a standing "warn me under $X" floor. `--json` and
    # `--verbose` are per-invocation output modes and stay CLI-only. No
    # `apply_literals`: `--min` already defaults None, and None means "no floor".
    userconfig.apply_defaults(args, "balance")
    try:
        from ..client import build_client_from_auth
        client = build_client_from_auth()
    except auth.AuthError as e:
        print(str(e), file=sys.stderr)
        return 2

    try:
        info = fetch_balance(client)
    except VeniceAPIError as e:
        print(f"balance: API error: {e}", file=sys.stderr)
        if e.status == 401:
            return 2
        if e.status == 429:
            return 4
        return 5

    if info is None:
        print("balance: API returned no data block", file=sys.stderr)
        return 5

    usd = info.get("usd")
    diem = info.get("diem")
    total = info.get("total")
    tier = info.get("tier")
    next_epoch = info.get("next_epoch")
    key_exp = info.get("key_expires")

    if args.json:
        json.dump(
            _response_meta.attach({
                "USD": usd,
                "DIEM": diem,
                "total_usd_equiv": total,
                "tier": tier,
                "next_epoch": next_epoch,
                "key_expires": key_exp,
                "spend_order": list(SPEND_ORDER),
                "notes": {
                    "DIEM": "epoch allowance from staked DIEM; resets at next_epoch",
                    "BUNDLED_CREDITS": "monthly bundle; drains before USD cash; not exposed via inference key",
                    "VCU": "tier compute units; not exposed via inference key",
                },
            }, getattr(client, "last_meta", None)),
            sys.stdout,
            indent=2,
            allow_nan=False,
        )
        sys.stdout.write("\n")
    elif args.verbose:
        print(f"Tier:           {tier or 'unknown'}")
        print(f"Spendable:      {format_balance_breakdown(info)}")
        if diem is not None:
            try:
                print(
                    f"  DIEM allow.:  {float(diem):.4f}  "
                    f"(this epoch; resets {next_epoch or '?'})"
                )
            except (TypeError, ValueError):
                print(f"  DIEM allow.:  {diem}")
        print("  monthly:      (not exposed via inference key; drains before cash)")
        print(f"  USD cash:     {format_usd(usd)}")
        print(f"Spend order:    {' -> '.join(SPEND_ORDER)}")
        print(f"Key expires:    {key_exp or 'never'}")
    else:
        print(format_usd(total))

    if args.min is not None:
        if total is None:
            print("balance: total unknown; cannot verify floor", file=sys.stderr)
            return 1
        if total < args.min:
            print(
                f"balance: total {format_usd(total)} is below floor "
                f"{format_usd(args.min)}",
                file=sys.stderr,
            )
            return 1

    return 0
