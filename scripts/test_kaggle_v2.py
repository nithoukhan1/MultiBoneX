"""Offline tests of the setup embedded in the three matched CBAM notebooks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import nbformat as nb
from kaggle_v2 import find_v2

BASE=Path(__file__).resolve().parents[1]

def mock_v2(folder):
    root=folder/'dataset'
    for region in 'Elbow Finger Forearm Hand Humerus LegANKLE LegFOOT LegHIP LegKNEE Shoulder Wrist'.split():
        for status in ('positive','negative'):
            (root/'train_val'/region/status).mkdir(parents=True)
    for name in ('metadata/MultiBoneX_V2_SHA256_Manifest.csv',
                 'reports/duplicate_analysis/perceptual_near_duplicate_candidates.csv'):
        p=folder/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.touch()
    return root

class MountTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mount=Path(tmp.name)

    def test_nested_and_legacy(self):
        (self.mount/'datasets/nithoukhan1/multibonex/MultiBoneX/train_valid').mkdir(parents=True)
        chosen=mock_v2(self.mount/'datasets/nithoukhan1/multibonex/MultiBoneX_V2/MultiBoneX_V2')
        self.assertEqual(find_v2(self.mount),chosen)
        self.assertEqual(find_v2(chosen.parent),chosen)

    def test_multiple_and_override(self):
        a=mock_v2(self.mount/'multibonex/MultiBoneX_V2')
        self.assertEqual(find_v2(self.mount),a)
        b=mock_v2(self.mount/'second')
        with self.assertRaisesRegex(ValueError,'ROOT_OVERRIDE'):
            find_v2(self.mount)
        self.assertEqual(find_v2(self.mount,root=b),b)

    def test_empty_or_partial(self):
        with self.assertRaisesRegex(FileNotFoundError,'Add Input'):
            find_v2(self.mount)
        (self.mount/'V1/train_valid').mkdir(parents=True)
        with self.assertRaisesRegex(FileNotFoundError,'V1'):
            find_v2(self.mount)
        (self.mount/'other/dataset/train_val').mkdir(parents=True)
        with self.assertRaisesRegex(FileNotFoundError,'missing metadata'):
            find_v2(self.mount)
        with self.assertRaisesRegex(ValueError,'V2_split.csv'):
            find_v2(self.mount,manifest=self.mount/'other.csv')

    def test_missing_class(self):
        root=mock_v2(self.mount/'broken')
        (root/'train_val/Wrist/negative').rmdir()
        with self.assertRaisesRegex(FileNotFoundError,'22 V2 class folders'):
            find_v2(self.mount)

    def test_generated(self):
        root=mock_v2(self.mount/'custom/MultiBoneX_V2')
        resolver=(BASE/'scripts/kaggle_v2.py').read_text(encoding='utf8').strip()
        for label,seed in [('07a',17),('07b',41),('07c',73)]:
            doc=nb.read(BASE/f'notebooks/{label}_cbam22_seed{seed}.ipynb',as_version=4)
            nb.validate(doc)
            for c in doc.cells[1:]:
                compile(c.source,label,'exec')
            setup=doc.cells[2].source
            self.assertIn(resolver,setup)
            self.assertNotIn('ROOT=Path(',setup)
            self.assertIn(f"'--seed','{seed}'",doc.cells[3].source)
            runtime={}
            exec(doc.cells[1].source,runtime)
            if seed==41:
                runtime.pop('ROOT_OVERRIDE')
                self.assertEqual(setup,(BASE/'notebooks/07b_setup_cell.txt').read_text(encoding='utf8'))
            snippet=setup[setup.index(resolver):setup.index('WORK=Path(')]
            exec(snippet.replace("mount='/kaggle/input'",'mount='+repr(str(self.mount))),runtime)
            self.assertEqual(runtime['ROOT'],root)

if __name__=='__main__':
    unittest.main()
