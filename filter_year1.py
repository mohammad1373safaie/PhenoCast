r"""
استخراج فقط «سال اول مطالعه» (2017-09-07 تا 2018-09-06) از فایل آماده PhenoStress
بدون نیاز به خواندن مجدد فایل ۵۱۰ مگابایتی sensing.csv (اجرا در کمتر از ۲ ثانیه)
"""

from pathlib import Path
import pandas as pd

# بررسی خودکار هر دو مسیر احتمالی فایل آماده شما
CANDIDATE_INPUTS = [
    Path(r"C:\Users\LOQ\Desktop\college_experience_phenostress.csv"),
    Path(r"D:\PROPOSAL\01proposal\update2\dataset new research student life\college_experience_phenostress.csv"),
]

START_DATE = "2017-09-07"
END_DATE = "2018-09-06"  # دقیقاً ۳۶۵ روز اول مطالعه (سال تحصیلی اول)
OUTPUT_PATH = Path(r"C:\Users\LOQ\Desktop\college_experience_year1.csv")


def main() -> None:
    input_path = next((p for p in CANDIDATE_INPUTS if p.exists()), None)
    if input_path is None:
        raise FileNotFoundError(
            "فایل college_experience_phenostress.csv در دسکتاپ یا پوشه دیتاست پیدا نشد."
        )

    print(f"[1/3] خواندن فایل یکپارچه از: {input_path}")
    df = pd.read_csv(input_path, dtype={"participant_id": str}, low_memory=False)

    print(f"[2/3] فیلتر کردن بازه سال اول ({START_DATE} تا {END_DATE})...")
    year1 = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].copy()

    # نگه‌داشتن فقط دانشجویانی که در سال اول حداقل یک پاسخ استرس معتبر دارند
    valid_ids = year1.loc[year1["stress"].notna(), "participant_id"].unique()
    year1 = year1[year1["participant_id"].isin(valid_ids)].copy()
    year1 = year1.sort_values(["participant_id", "date"]).reset_index(drop=True)

    print(f"[3/3] ذخیره خروجی سال اول در: {OUTPUT_PATH}")
    year1.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    stress_counts = year1.groupby("participant_id")["stress"].apply(lambda s: s.notna().sum())
    print("\n================ گزارش فایل سال اول ================")
    print(f"فایل خروجی:                     {OUTPUT_PATH}")
    print(f"تعداد کل سطرها (دانشجو-روز):    {len(year1):,}")
    print(f"تعداد دانشجویان فعال در سال اول: {year1['participant_id'].nunique():,}")
    print(f"دانشجویان با حداقل ۲۰ پاسخ:     {int((stress_counts >= 20).sum()):,}")
    print(f"تعداد روزهای دارای نمره استرس:  {int(year1['stress'].notna().sum()):,}")
    print(f"بازه تاریخی:                    {year1['date'].min()} تا {year1['date'].max()}")
    print("====================================================")


if __name__ == "__main__":
    main()