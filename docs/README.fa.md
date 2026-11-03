# راهنمای کوتاه اجرای ارزیابی NEXUS

کد اصلی در پوشه `nexus` است. پوشه `nexus_pilot` نسخه قدیمی آزمایشی است و در نتایج مقاله جدید استفاده نمی‌شود.

## ترتیب کار

۱. GPU را در MoLab فعال کن و ریپو را کلون و نصب کن:

```bash
git clone https://github.com/sepehrmustafavi/nexusv2.git
cd nexusv2
python -m pip install -e .
python -m nexus environment --output reports/environment.json
```

۲. فایل رسمی SenticNet 8 و XMLهای رسمی Restaurant را تهیه کن. مسیرها و قالب دقیق در README انگلیسی و `docs/DATA.md` آمده است. فایل دانش را تبدیل کن:

```bash
python -m nexus convert-knowledge --input /path/to/senticnet8.py \
  --version 8 --output data/resources/senticnet8.json
```

۳. برای شروع فقط MAMS و GoEmotions را برای DeBERTa آماده کن:

```bash
python -m nexus prepare --dataset mams --model deberta \
  --resource data/resources/senticnet8.json
python -m nexus prepare --dataset goemotions --model deberta \
  --resource data/resources/senticnet8.json
```

۴. چهار فایل پایلوت در `configs/pilot_*.json` هستند. نمونه اجرا:

```bash
python -m nexus train --config configs/pilot_mams_nexus.json \
  --prepared data/prepared/mams/deberta --output runs/pilot --max-updates 200
```

همان فرمان را دوباره اجرا کن تا آموزش ادامه پیدا کند. این بار تعداد epoch، زمان و حافظه واقعی را اندازه می‌گیریم؛ اعداد تست محلی، نتیجه مقاله نیستند.

۵. بعد از پایلوت، داده‌های بقیه ترکیب‌های مدل/دیتاست را آماده کن. تنظیم learning rate فقط با validation انجام می‌شود:

```bash
python scripts/make_hpo_configs.py
python -m nexus tune --config configs/hpo/deberta-mams-nexus-lora.json \
  --prepared data/prepared/mams/deberta --output runs --max-updates 200
```

برای هر فایل تولیدشده در `configs/hpo` این کار انجام می‌شود. پس از تکمیل همه انتخاب‌ها:

```bash
python -m nexus plan --selections selections --output configs/final.json
python -m nexus next --plan configs/final.json --output runs --max-updates 200
```

هر بار اجرای `next` فقط یکی از آزمایش‌ها را تا سقف تعیین‌شده جلو می‌برد. فایل نوت‌بوک `notebooks/molab.py` همین کار را با دکمه در محیط marimo انجام می‌دهد. آزمایش‌های SenticVec به آماده‌سازی جداگانه فایل دانش و spaCy نیاز دارند؛ مراحل کامل در README آمده است.

۶. فقط بعد از نهایی‌شدن تنظیمات، نتایج test را بگیر:

```bash
python scripts/evaluate_selected.py --plan configs/final.json --runs runs --limit 1
python -m nexus report --runs runs --output reports
```

## تعداد آزمایش‌ها

- ۱۰۲ آموزش نهایی در طرح اصلی؛ شامل ۶ اجرای SenticVec.
- ۲۴ اجرای اضافه برای تنظیم learning rate؛ اجرای منتخب seed اول دوباره استفاده می‌شود.
- جمعاً ۱۲۶ کار آموزشی مستقل، به‌جز پایلوت.
- DoRA اختیاری است و با `--dora` به طرح اضافه می‌شود؛ Full fine-tuning در طرح اصلی نیست.

## تفاوت LoRA و Flexible-TADA

هر دو سیاست آموزش backbone هستند. در هر دو، معماری NEXUS و ماژول‌های دانش همان ساختار را دارند. مقایسه Flexible-TADA روی MAMS و GoEmotions شامل هر دو حالت با دانش و بدون دانش است تا اثر خود روش آموزش با اثر NEXUS مخلوط نشود.

## ذخیره فایل‌ها

روی ماندگاری خودکار فایل‌های ساخته‌شده در نشست MoLab حساب نکن. پوشه اجرا، checkpointها، داده‌های آماده، selectionها و پلن نهایی را در محل ماندگار نگه دار. گزینه `--mirror` تنها وقتی مفید است که مقصد واقعاً خارج از فضای موقت نشست باشد. مراحل دقیق در `docs/MOLAB.md` آمده است.
