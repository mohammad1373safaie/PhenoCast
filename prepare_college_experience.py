r"""
آماده‌سازی دیتاست College Experience Study (Nepal et al., 2024)
برای ورود مستقیم به نرم‌افزار پژوهشی PhenoStress

مسیر پیش‌فرض فایل‌های شما:
    D:\PROPOSAL\01proposal\update2\dataset new research student life

خروجی نهایی:
    college_experience_phenostress.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

# ==============================================================================
# ۱. تنظیم مسیرها (در صورت جابه‌جایی پوشه، فقط همین مسیر را تغییر دهید)
# ==============================================================================
DATASET_DIR = Path(r"D:\PROPOSAL\01proposal\update2\dataset new research student life")
EMA_PATH = DATASET_DIR / "EMA" / "general_ema.csv"
SENSING_PATH = DATASET_DIR / "Sensing" / "sensing.csv"
OUTPUT_PATH = DATASET_DIR / "college_experience_phenostress.csv"

# ستون‌های کلیدی مورد نیاز از sensing.csv (مشترک بین اندروید و iOS + پیاده‌روی یکپارچه)
SENSING_WANTED_COLS = [
    "uid",
    "day",
    "is_ios",
    # کیفیت ثبت حسگر (حداکثر ۲۴ ساعت در روز)
    "quality_activity",
    "quality_loc",
    # فعالیت بدنی
    "act_still_ep_0",
    "act_in_vehicle_ep_0",
    "act_on_bike_ep_0",
    "act_on_foot_ep_0",     # Android only
    "act_walking_ep_0",     # iOS only
    "act_running_ep_0",     # iOS only
    # جابه‌جایی و مکان‌های معنایی (ساعت در روز)
    "loc_dist_ep_0",
    "loc_visit_num_ep_0",
    "loc_max_dis_from_campus_ep_0",
    "loc_study_dur",
    "loc_home_dur",
    "loc_self_dorm_dur",
    "loc_other_dorm_dur",
    "loc_social_dur",
    "loc_food_dur",
    "loc_leisure_dur",
    "loc_workout_dur",
    # رفتار در مکان مطالعه و خانه (دقیقه در هر ساعت حضور)
    "loc_study_still",
    "loc_study_unlock_duration",
    "loc_home_still",
    "loc_home_unlock_duration",
    # خواب و ریتم شبانه‌روزی
    "sleep_duration",
    "sleep_start",
    "sleep_end",
    # استفاده از تلفن همراه (صفحه‌نمایش / باز کردن قفل)
    "unlock_duration_ep_0",
    "unlock_duration_ep_1",  # 12am - 9am
    "unlock_duration_ep_3",  # 6pm - 12am
    "unlock_num_ep_0",
]

# نام‌های رزروشده داخلی PhenoStress (نباید در ورودی باشند)
RESERVED_COLS = {
    "feature_stress_today",
    "feature_stress_lag1",
    "feature_stress_mean7",
    "feature_history_days",
    "feature_weekday_sin",
    "feature_weekday_cos",
    "feature_coverage",
}


def parse_yyyymmdd(series: pd.Series) -> pd.Series:
    """تبدیل تاریخ YYYYMMDD به قالب استاندارد ISO (YYYY-MM-DD)."""
    cleaned = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    dt = pd.to_datetime(cleaned, format="%Y%m%d", errors="coerce")
    return dt.dt.strftime("%Y-%m-%d")


def load_ema(path: Path) -> pd.DataFrame:
    print(f"[1/4] خواندن فایل EMA از: {path}")
    if not path.exists():
        raise FileNotFoundError(f"فایل EMA پیدا نشد: {path}")

    header = pd.read_csv(path, nrows=0).columns.str.strip().tolist()
    usecols = [c for c in ["uid", "day", "stress", "social_level", "phq4_score"] if c in header]

    ema = pd.read_csv(path, usecols=usecols, dtype={"uid": str}, low_memory=False)
    ema.columns = ema.columns.str.strip()

    ema["participant_id"] = ema["uid"].astype(str).str.strip()
    ema["date"] = parse_yyyymmdd(ema["day"])
    ema["stress"] = pd.to_numeric(ema["stress"], errors="coerce")

    # کنترل بازه معتبر استرس در general_ema (۱ تا ۵)
    invalid_stress = (ema["stress"] < 1) | (ema["stress"] > 5)
    if invalid_stress.any():
        print(f"    هشدار: {int(invalid_stress.sum())} مقدار استرس خارج از بازه ۱ تا ۵ به NaN تبدیل شد.")
        ema.loc[invalid_stress, "stress"] = np.nan

    # حذف سطرهای بدون شناسه یا تاریخ معتبر
    ema = ema.dropna(subset=["participant_id", "date"])
    ema = ema[ema["participant_id"] != ""]

    # اگر در یک روز چند پاسخ برای یک دانشجو ثبت شده باشد، آخرین پاسخ معتبر همان روز نگه داشته می‌شود
    dup_count = int(ema.duplicated(subset=["participant_id", "date"]).sum())
    if dup_count > 0:
        print(f"    رفع {dup_count} سطر تکراری (دانشجو-روز) در EMA با نگه‌داشتن آخرین پاسخ معتبر روز...")
        ema = (
            ema.groupby(["participant_id", "date"], as_index=False)
            .agg(lambda s: s.dropna().iloc[-1] if s.dropna().shape[0] > 0 else np.nan)
        )

    keep_cols = ["participant_id", "date", "stress"]
    if "social_level" in ema.columns:
        ema["feature_ema_social_level"] = pd.to_numeric(ema["social_level"], errors="coerce")
        keep_cols.append("feature_ema_social_level")
    if "phq4_score" in ema.columns:
        ema["feature_ema_phq4_score"] = pd.to_numeric(ema["phq4_score"], errors="coerce")
        keep_cols.append("feature_ema_phq4_score")

    print(f"    تعداد سطرهای یکتای EMA: {len(ema):,} | تعداد پاسخ‌های معتبر استرس: {ema['stress'].notna().sum():,}")
    return ema[keep_cols]


def load_sensing(path: Path) -> pd.DataFrame:
    print(f"[2/4] خواندن فایل حسگرها (۵۱۰ مگابایت - فقط ستون‌های ضروری) از: {path}")
    if not path.exists():
        raise FileNotFoundError(f"فایل Sensing پیدا نشد: {path}")

    raw_cols = pd.read_csv(path, nrows=0).columns.tolist()
    stripped_map = {c.strip(): c for c in raw_cols}
    cols_to_read = [stripped_map[c] for c in SENSING_WANTED_COLS if c in stripped_map]

    missing_wanted = [c for c in SENSING_WANTED_COLS if c not in stripped_map]
    if missing_wanted:
        print(f"    توجه: این ستون‌ها در فایل شما نبودند و نادیده گرفته شدند: {missing_wanted}")

    df = pd.read_csv(path, usecols=cols_to_read, dtype={stripped_map["uid"]: str}, low_memory=False)
    df.columns = df.columns.str.strip()

    df["participant_id"] = df["uid"].astype(str).str.strip()
    df["date"] = parse_yyyymmdd(df["day"])
    df = df.dropna(subset=["participant_id", "date"])
    df = df[df["participant_id"] != ""]

    numeric_cols = [c for c in df.columns if c not in ("uid", "day", "participant_id", "date")]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # رفع سطرهای تکراری احتمالی در sensing.csv
    dup_count = int(df.duplicated(subset=["participant_id", "date"]).sum())
    if dup_count > 0:
        print(f"    رفع {dup_count} سطر تکراری (دانشجو-روز) در Sensing با میانگین‌گیری مقادیر معتبر...")
        df = df.groupby(["participant_id", "date"], as_index=False)[numeric_cols].mean()

    # --------------------------------------------------------------------------
    # ساخت ستون quality_coverage (بین ۰ و ۱، مشترک برای اندروید و iOS)
    # --------------------------------------------------------------------------
    q_cols = []
    if "quality_activity" in df.columns:
        q_cols.append((df["quality_activity"] / 24.0).clip(0.0, 1.0))
    if "quality_loc" in df.columns:
        q_cols.append((df["quality_loc"] / 24.0).clip(0.0, 1.0))

    if q_cols:
        quality_coverage = pd.concat(q_cols, axis=1).mean(axis=1, skipna=True).clip(0.0, 1.0)
    else:
        quality_coverage = pd.Series(np.nan, index=df.index)

    # --------------------------------------------------------------------------
    # ساخت ویژگی‌های استاندارد با پیشوند feature_
    # --------------------------------------------------------------------------
    out = pd.DataFrame({
        "participant_id": df["participant_id"],
        "date": df["date"],
        "quality_coverage": quality_coverage,
    })

    # ۱. فعالیت بدنی یکپارچه بین اندروید و iOS
    if "act_still_ep_0" in df.columns:
        out["feature_act_still_h"] = df["act_still_ep_0"] / 3600.0
        out["feature_act_still_ratio"] = (df["act_still_ep_0"] / 86400.0).clip(0.0, 1.0)

    if "act_in_vehicle_ep_0" in df.columns:
        out["feature_act_vehicle_min"] = df["act_in_vehicle_ep_0"] / 60.0

    if "act_on_bike_ep_0" in df.columns:
        out["feature_act_bike_min"] = df["act_on_bike_ep_0"] / 60.0

    # پیاده‌روی: در اندروید act_on_foot_ep_0 و در iOS مجموع walking و running
    ios_foot = pd.Series(np.nan, index=df.index)
    if "act_walking_ep_0" in df.columns and "act_running_ep_0" in df.columns:
        ios_foot = df[["act_walking_ep_0", "act_running_ep_0"]].sum(axis=1, min_count=1)
    elif "act_walking_ep_0" in df.columns:
        ios_foot = df["act_walking_ep_0"]

    android_foot = df["act_on_foot_ep_0"] if "act_on_foot_ep_0" in df.columns else pd.Series(np.nan, index=df.index)
    out["feature_walking_min"] = android_foot.combine_first(ios_foot) / 60.0

    # ۲. مکان و تحرک
    if "loc_dist_ep_0" in df.columns:
        out["feature_loc_dist_km"] = df["loc_dist_ep_0"] / 1000.0
    if "loc_visit_num_ep_0" in df.columns:
        out["feature_loc_visit_num"] = df["loc_visit_num_ep_0"]
    if "loc_max_dis_from_campus_ep_0" in df.columns:
        out["feature_max_dist_campus_km"] = df["loc_max_dis_from_campus_ep_0"] / 1000.0

    loc_map = {
        "loc_study_dur": "feature_study_dur_h",
        "loc_home_dur": "feature_home_dorm_dur_h",
        "loc_self_dorm_dur": "feature_self_dorm_dur_h",
        "loc_other_dorm_dur": "feature_other_dorm_dur_h",
        "loc_social_dur": "feature_social_dur_h",
        "loc_food_dur": "feature_food_dur_h",
        "loc_leisure_dur": "feature_leisure_dur_h",
        "loc_workout_dur": "feature_workout_dur_h",
        "loc_study_still": "feature_study_still_min_per_h",
        "loc_study_unlock_duration": "feature_study_unlock_min_per_h",
        "loc_home_still": "feature_home_still_min_per_h",
        "loc_home_unlock_duration": "feature_home_unlock_min_per_h",
    }
    for src, dst in loc_map.items():
        if src in df.columns:
            out[dst] = df[src]

    # ۳. خواب و ریتم شبانه‌روزی (در فرهنگ داده: هر ۷.۵ واحد معادل ۱ ساعت پس از ۸ شب است)
    if "sleep_duration" in df.columns:
        out["feature_sleep_dur_h"] = df["sleep_duration"]
    if "sleep_start" in df.columns:
        out["feature_fpp_circadian_delay"] = df["sleep_start"] / 7.5
    if "sleep_end" in df.columns:
        out["feature_sleep_end_h"] = df["sleep_end"] / 7.5

    # ۴. استفاده از گوشی
    if "unlock_duration_ep_0" in df.columns:
        out["feature_unlock_dur_min"] = df["unlock_duration_ep_0"] / 60.0
    if "unlock_duration_ep_1" in df.columns:
        out["feature_unlock_night_min"] = df["unlock_duration_ep_1"] / 60.0
    if "unlock_duration_ep_3" in df.columns:
        out["feature_unlock_evening_min"] = df["unlock_duration_ep_3"] / 60.0
    if "unlock_num_ep_0" in df.columns:
        out["feature_unlock_num"] = df["unlock_num_ep_0"]

    # ۵. ویژگی‌های ترکیبی رفتاری همان روز (feature++ بدون نشت آینده)
    if "loc_study_dur" in df.columns and "loc_study_unlock_duration" in df.columns:
        focus_factor = 1.0 - (df["loc_study_unlock_duration"].clip(0.0, 60.0) / 60.0)
        out["feature_fpp_focused_study"] = df["loc_study_dur"] * focus_factor

    if "unlock_duration_ep_1" in df.columns and "unlock_duration_ep_0" in df.columns:
        denom = df["unlock_duration_ep_0"].replace(0, np.nan)
        out["feature_fpp_night_phone_ratio"] = (df["unlock_duration_ep_1"] / denom).clip(0.0, 1.0)

    if "is_ios" in df.columns:
        out["feature_is_ios"] = df["is_ios"]

    print(f"    تعداد سطرهای یکتای Sensing: {len(out):,}")
    return out


def main() -> None:
    ema = load_ema(EMA_PATH)
    sensing = load_sensing(SENSING_PATH)

    print("[3/4] اتصال Outer Join روی (participant_id, date) و مرتب‌سازی زمانی...")
    merged = pd.merge(sensing, ema, on=["participant_id", "date"], how="outer")
    merged = merged.sort_values(["participant_id", "date"]).reset_index(drop=True)

    # چیدمان استاندارد ستون‌ها
    core_cols = ["participant_id", "date", "stress", "quality_coverage"]
    feature_cols = sorted([c for c in merged.columns if c.startswith("feature_")])

    # بررسی عدم تداخل با نام‌های رزروشده PhenoStress
    collisions = set(feature_cols).intersection(RESERVED_COLS)
    if collisions:
        raise ValueError(f"تداخل با ستون‌های رزروشده PhenoStress: {collisions}")

    merged = merged[core_cols + feature_cols]

    # پاک‌سازی مقادیر نامتناهی (inf / -inf -> NaN)
    num_cols = ["stress", "quality_coverage"] + feature_cols
    merged[num_cols] = merged[num_cols].replace([np.inf, -np.inf], np.nan)

    # --------------------------------------------------------------------------
    # [4/4] کنترل کیفیت نهایی (QC Self-Check) و ذخیره
    # --------------------------------------------------------------------------
    print("[4/4] بررسی کیفیت نهایی و ذخیره خروجی...")
    assert merged.duplicated(subset=["participant_id", "date"]).sum() == 0, "خطا: سطر تکراری وجود دارد!"
    assert merged["participant_id"].isna().sum() == 0, "خطا: شناسه خالی وجود دارد!"
    assert merged["date"].isna().sum() == 0, "خطا: تاریخ خالی وجود دارد!"

    valid_q = merged["quality_coverage"].dropna()
    if len(valid_q) > 0:
        assert (valid_q >= 0.0).all() and (valid_q <= 1.0).all(), "خطا: quality_coverage خارج از بازه ۰ تا ۱ است!"

    merged.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    stress_per_student = merged.groupby("participant_id")["stress"].apply(lambda s: s.notna().sum())
    print("\n================ گزارش نهایی آماده‌سازی ================")
    print(f"فایل خروجی با موفقیت ساخته شد:\n  {OUTPUT_PATH}")
    print(f"تعداد کل سطرها (دانشجو-روز):  {len(merged):,}")
    print(f"تعداد کل دانشجویان یکتا:      {merged['participant_id'].nunique():,}")
    print(f"دانشجویان با حداقل ۲۰ پاسخ استرس: {int((stress_per_student >= 20).sum()):,}")
    print(f"تعداد کل روزهای دارای نمره استرس: {int(merged['stress'].notna().sum()):,}")
    print(f"بازه تاریخی:                  {merged['date'].min()} تا {merged['date'].max()}")
    print(f"تعداد ویژگی‌های حسگری (feature_*): {len(feature_cols)}")
    print("وضعیت کنترل کیفیت (QC):       تأییدشده (۰ تکراری، ۰ نامتناهی، پوشش در بازه [۰, ۱])")
    print("========================================================")


if __name__ == "__main__":
    main()