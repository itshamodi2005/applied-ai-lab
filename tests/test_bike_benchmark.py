import unittest
import tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from bike_benchmark import evaluate, load_series

class BikeTests(unittest.TestCase):
    def test_constant_series(self):
        series=pd.Series(np.full(100,50.),index=pd.date_range("2020-01-01",periods=100))
        result=evaluate(series,holdout=28)
        self.assertEqual(result["first_training_days"],72)
        self.assertEqual(len(result["weekly_mae"]),4)
        for error in result["mae_rentals"].values():
            self.assertAlmostEqual(error,0.)
    def test_archive_ignores_other_columns(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"fixture.zip"
            with ZipFile(path,"w") as archive:
                archive.writestr("day.csv","dteday,cnt,casual,registered\n2011-01-02,20,1,19\n2011-01-01,10,2,8\n")
            self.assertEqual(load_series(path).tolist(),[10.,20.])
