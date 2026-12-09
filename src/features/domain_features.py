"""业务衍生特征：全部为行内确定性变换（无需 fit），所依赖的列不存在时跳过并记录。"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 名称: (分子, 分母)；比值均为“分子 / 分母”，分母为 0 记缺失
STATIC_RATIOS = {
    "DOM_CREDIT_ANNUITY_RATIO": ("credamount_770A", "annuity_780A"),       # 近似期数
    "DOM_PRICE_CREDIT_RATIO": ("price_1097A", "credamount_770A"),          # 商品价 / 授信额
    "DOM_QUERY_DENSITY_30_360": ("days30_165L", "days360_512L"),            # 近期查询密度
    "DOM_QUERY_DENSITY_90_360": ("days90_310L", "days360_512L"),
}
CROSS_RATIOS = {
    "DOM_ANNUITY_INCOME_RATIO": ("annuity_780A", "PER0_mainoccupationinc_384A"),   # 还款负担比
    "DOM_CREDIT_INCOME_RATIO": ("credamount_770A", "PER0_mainoccupationinc_384A"),  # 授信收入比
    "DOM_PREV_CREDIT_TO_CURRENT": ("APP_credamount_590A_mean", "credamount_770A"),
    "DOM_EMPLOYED_AGE_RATIO": ("PER0_empl_employedfrom_271_DAYS", "PER0_birth_259_DAYS"),
    "DOM_TAX_INCOME_RATIO": ("TAXA_amount_4527230A_mean", "PER0_mainoccupationinc_384A"),
    "DOM_CB_DEBT_INCOME_RATIO": ("CBA_outstandingamount_362A_sum", "PER0_mainoccupationinc_384A"),
}

# 每个业务衍生特征的来源列（供合规守卫追溯：来源含受保护属性的衍生特征同样被拦截）
DOM_SOURCES: dict[str, tuple[str, ...]] = {**STATIC_RATIOS, **CROSS_RATIOS, "DOM_AGE_YEARS": ("dateofbirth_337_DAYS",)}


def _ratios(df: pd.DataFrame, spec: dict[str, tuple[str, str]], log: dict[str, str]) -> dict[str, pd.Series]:
    out = {}
    for name, (a, b) in spec.items():
        if a in df.columns and b in df.columns:
            den = df[b].astype("float64")
            out[name] = (df[a].astype("float64") / den.where(den != 0)).astype("float32")
            log[name] = f"{a} / {b}"
        else:
            log[name] = f"skipped: missing {[c for c in (a, b) if c not in df.columns]}"
    return out


def home_credit_domain(df: pd.DataFrame, static_cols: list[str], depth1_cols: list[str]
                       ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """返回 (仅依赖静态表的特征, 依赖多表的交叉特征, 构建日志)。"""
    log: dict[str, str] = {}
    st = _ratios(df, STATIC_RATIOS, log)
    if "dateofbirth_337_DAYS" in df.columns:
        st["DOM_AGE_YEARS"] = (df["dateofbirth_337_DAYS"] / 365.25).astype("float32")
        log["DOM_AGE_YEARS"] = "dateofbirth_337_DAYS / 365.25"
    st["DOM_STATIC_N_MISSING"] = df[static_cols].isna().sum(axis=1).astype("float32")
    cr = _ratios(df, CROSS_RATIOS, log)
    cr["DOM_DEPTH1_N_MISSING"] = df[depth1_cols].isna().sum(axis=1).astype("float32")
    return pd.DataFrame(st, index=df.index), pd.DataFrame(cr, index=df.index), log


def ieee_domain(df: pd.DataFrame) -> pd.DataFrame:
    """交易金额与一天内时刻（不含绝对时间）。"""
    return pd.DataFrame({"DOM_LOG_AMT": np.log1p(df["TransactionAmt"]).astype("float32"),
                         "DOM_HOUR": ((df["TransactionDT"] // 3600) % 24).astype("float32"),
                         "DOM_AMT_CENTS": (df["TransactionAmt"] * 100 % 100).round().astype("float32")}, index=df.index)
