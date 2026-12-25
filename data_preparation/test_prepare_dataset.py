"""Run with python -m unittest -v from the project directory."""
import json
import unittest
from collections import Counter
from itertools import chain, zip_longest

from prepare_dataset import (OUTPUT, QUOTAS, annotate, audit, clean, compatible,
                             key, read_csv, validate_row)


class AnnotationTests(unittest.TestCase):
    def test_pdf_example(self):
        row = annotate(
            "عايز أحجز {ticket} من {start} ل{end} {date} {time} {count}",
            dict(ticket=("service", "تذكرة"), start=("origin", "القاهرة"),
                 end=("destination", "إسكندرية"), date=("date", "بكرة"),
                 time=("time", "الساعة سبعة الصبح"), count=("passengers", "لشخصين")))
        validate_row(row)
        self.assertEqual(row["Sentence"], "عايز أحجز تذكرة من القاهرة لإسكندرية بكرة الساعة سبعة الصبح لشخصين")
        self.assertEqual(row["Tokens"][5:7], ["ل", "إسكندرية"])
        self.assertEqual(row["BIO_Tags"][5:7], ["O", "B-DESTINATION"])
        self.assertEqual(row["BIO_Tags"][-4:], ["B-TIME", "I-TIME", "I-TIME", "B-PASSENGERS"])

    def test_old_and_new_time(self):
        row = annotate("خليها {new} بدل {old}", {"old": ("old_time", "الساعة ٥"),
                                                  "new": ("time", "الساعة ٧")})
        validate_row(row)
        self.assertEqual(row["Slots"]["time"], "الساعة ٧")
        self.assertEqual(row["BIO_Tags"].count("B-TIME"), 2)

    def test_invalid_bio_is_rejected(self):
        row = annotate("اطلبلي {ride}", {"ride": ("service", "تاكسي")})
        row["BIO_Tags"][-1] = "I-SERVICE"
        with self.assertRaisesRegex(ValueError, "BIO"):
            validate_row(row)

    def test_incorrect_offsets_are_rejected(self):
        row = annotate("رايح {city}", {"city": ("destination", "بني سويف")})
        row["Offsets"][-1][0] += 1
        with self.assertRaisesRegex(ValueError, "offsets"):
            validate_row(row)

    def test_normalization_for_comparison_only(self):
        self.assertEqual(clean("  مش\u200f   عايز  ٣ تذاكر ؟ "), "مش عايز ٣ تذاكر؟")
        self.assertEqual(key("أحجز ٣ تذاكر؟"), key("احجز 3 تذاكر"))
        self.assertFalse(compatible({"origin": "إسكندرية", "destination": "اسكندريه"}))
        self.assertFalse(compatible({"old_size": "٤٢", "size": "42"}))

    def test_duplicate_is_rejected(self):
        row = next(read_csv(OUTPUT / "train_dataset.csv"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit([row, row])


class ExportTests(unittest.TestCase):
    def test_full_dataset_and_report(self):
        rows = list(read_csv(OUTPUT / "dataset.csv"))
        report = audit(rows)
        saved = json.loads((OUTPUT / "quality_report.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 27000)
        self.assertEqual(report["augmented_train"], 2700)
        self.assertEqual(report["splits"], {"train": 18900, "validation": 4050, "test": 4050})
        for field, value in report.items():
            self.assertEqual(value, saved[field])

    def test_files_match_and_labels_are_covered(self):
        full = read_csv(OUTPUT / "dataset.csv")
        parts, labels = [], {}
        for split in QUOTAS:
            rows = list(read_csv(OUTPUT / f"{split}_dataset.csv"))
            self.assertTrue(all(row["Split"] == split for row in rows))
            labels[split] = set(chain.from_iterable(row["BIO_Tags"] for row in rows))
            self.assertEqual(len(Counter(row["Intent"] for row in rows)), 5)
            parts.append(rows)
        self.assertEqual(labels["validation"], labels["train"])
        self.assertEqual(labels["test"], labels["train"])
        for one, two in zip_longest(full, chain.from_iterable(parts)):
            if one != two:
                self.fail("The combined CSV and the split files differ")


if __name__ == "__main__":
    unittest.main()
