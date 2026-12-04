import tempfile, unittest
from pathlib import Path
import pandas as pd
from experiment import demo, load, run
class Tests(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); f=p/'data.csv'; demo(f)
            d,cols,counts=load([f]); self.assertEqual(len(d),6000)
            meta,metrics=run([f],p/'out',True)
            self.assertEqual(len(metrics),3)
            self.assertTrue(meta['synthetic'])
            for row in metrics.itertuples():
                self.assertEqual(row.tn+row.fp+row.fn+row.tp,1500)
                self.assertAlmostEqual(row.recall,row.tp/(row.tp+row.fn))
                self.assertAlmostEqual(row.false_positive_rate,row.fp/(row.fp+row.tn))
    def test_duplicate_and_bad_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'data.csv'; demo(f); d=pd.read_csv(f); pd.concat([d,d.iloc[:1]]).to_csv(f,index=False)
            self.assertEqual(load([f])[2]['removed_duplicate_rows'],1)
            d.loc[0,'Label']='NonDoH'; d.to_csv(f,index=False)
            with self.assertRaises(ValueError): load([f])
if __name__=='__main__': unittest.main()
