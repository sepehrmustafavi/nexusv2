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

۴. پایلوت در مسیر اصلی لازم نیست. داده‌های بقیه ترکیب‌های مدل/دیتاست را آماده کن و مستقیماً تنظیم learning rate را فقط با validation انجام بده:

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
python -m nexus report --plan configs/final.json --runs runs --output reports
```

## تعداد آزمایش‌ها

- ۵۴ اجرای اصلی با DeBERTa و LoRA: سه روش روی هر شش دیتاست و سه seed.
- ۱۸ اجرای ablation برای context_free، no_gate و unbounded روی MAMS و GoEmotions.
- ۱۸ اجرای اضافه برای تنظیم learning rate. اجرای منتخب seed اول دوباره استفاده می‌شود.
- جمعاً ۹۰ کار آموزشی مستقل، بدون پایلوت. گزینه‌های اختیاری: `--roberta`، `--flex`، `--dora` و `--senticvec`.

ablation جدید `context_free` ورودی context را هم از relevance و هم از gate حذف می‌کند؛ کران خروجی و dropout حفظ می‌شوند. این کنترل با `uniform` و `no_gate` فرق دارد، چون در هرکدام از آن دو هنوز یک مسیر انتخاب وابسته به context باقی می‌ماند.

گزارش فقط اجراهای پلن نهایی را می‌خواند و ناسازگاری کد، داده یا تنظیمات را رد می‌کند. فایل `inventory.json` کمبود آزمایش یا تحلیل را مشخص می‌کند. تحلیل کمک/آسیب دانش نسبت به شاخه متن همان مدل آموزش‌دیده است؛ با مقایسه دو مدل مستقل اشتباه نشود. بازبینی انسانی را پس از تکمیل واقعی annotationها با `audit-summary` خلاصه کن؛ قالب خالی پذیرفته نمی‌شود.

## تفاوت LoRA و Flexible-TADA

هر دو سیاست آموزش backbone هستند. در هر دو، معماری NEXUS و ماژول‌های دانش همان ساختار را دارند. مقایسه Flexible-TADA روی MAMS و GoEmotions شامل هر دو حالت با دانش و بدون دانش است تا اثر خود روش آموزش با اثر NEXUS مخلوط نشود.

## ذخیره فایل‌ها

روی ماندگاری خودکار فایل‌های ساخته‌شده در نشست MoLab حساب نکن. پوشه اجرا، checkpointها، داده‌های آماده، selectionها و پلن نهایی را در محل ماندگار نگه دار. گزینه `--mirror` تنها وقتی مفید است که مقصد واقعاً خارج از فضای موقت نشست باشد. مراحل دقیق در `docs/MOLAB.md` آمده است.

### ارزیابی تکمیلی حذف رکوردهای دانش

دامنهٔ گزارش تکمیل‌شده ۴۵ ارزیابی روی چهار دیتاست است. آزمایش تکمیلی فقط
با checkpoint موجود روی MAMS و SemEval-2014 اجرا می‌شود.
[راهنمای اجرا و تفسیر](../README.md#supplemental-knowledge-record-deletion-evaluation).
