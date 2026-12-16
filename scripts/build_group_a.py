"""Build clean, standalone Phase 09 Kaggle launchers from the Phase 08 template."""
from copy import deepcopy
from pathlib import Path
import nbformat as nb

BASE=Path(__file__).resolve().parents[1]
REV='75e944e797438764d4da051e4c4b547cd63835f3'
JOBS=[('09a','flat22',17),('09b','se22',17),('09c','binary',17),('09d','uniform',17)]
PARAMS={'flat22':10730046,'se22':11026590,'binary':10699306,'uniform':10751764}
TITLES={'flat22':'Plain 22-class classification','se22':'22 classes with added Squeeze-and-Excitation',
        'binary':'Direct binary classification','uniform':'Hierarchical classification with uniform pooling'}
DETAILS={'flat22':'The standard EfficientNet-B3 classifier predicts the 22 region and status combinations.',
         'se22':'One extra channel gate with reduction ratio 16 follows the final B3 feature block.',
         'binary':'The classifier predicts two statuses. The region label is retained for stratified evaluation. Joint accuracy and joint macro F1 do not apply.',
         'uniform':'All 196 local positions receive the same weight. The model retains the regional embeddings and the conditional status classifier.'}
def build():
    template=nb.read(BASE/'notebooks/08a_wide_seed17.ipynb',as_version=4)
    for label,arm,seed in JOBS:
        name=f'{label}_{arm}_seed{seed}'
        doc=deepcopy(template)
        doc.cells[0].source=f"""# {label} | {TITLES[arm]}

{DETAILS[arm]}

Import this notebook privately on Kaggle. Attach nithoukhan1/multibonex, enable internet and select one GPU. Leave the settings unchanged for a fresh run. Use Save Version and Run All. The setup locates V2 automatically and checks the pinned source files.

This development run uses seed {seed}, 7,306 training images and 1,826 validation images. No BoneFract data or earlier checkpoints are required. No official test image is scored. Save the executed notebook and complete output ZIP privately with the same stem **{name}**."""
        doc.cells[1].source=f"ARM = {arm!r}\nREV = {REV!r}\nMANIFEST = None\nRESUME = None\nROOT_OVERRIDE = None\nCODE_HASHES = {HASHES!r}"
        doc.cells[2].source=doc.cells[2].source.replace('phase 06','phase 08')
        loss_keys={'binary':"{'binary_cross_entropy_2logits'}",'uniform':"{'anatomy','status','rank_unweighted'}"}.get(arm,"{'joint_cross_entropy'}")
        doc.cells[4].source=doc.cells[4].source.replace('10843284',str(PARAMS[arm])).replace(
            "{'anatomy','status','rank_unweighted'}",loss_keys).replace(
            "print('Epoch one batch schedule'", """assert cfg['split_sha256']=='7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8'
assert logs[0]['plan_sha256']=='ca562bb9a7c9e1febcc6085fd2df685cd4358ff0abff81d1b353ebcaeac8a08b'
assert len(logs)==summary['epochs_run'] and cfg['batch']==32
assert len(cfg['class_order'])==(2 if ARM=='binary' else 22)
assert ('joint_accuracy' in summary['metrics'])==(ARM!='binary')
assert len(summary['metrics']['regional_auroc'])==11
assert len((DEST/'validation_predictions.csv').read_text().splitlines())==1827
print('Epoch one batch schedule'""")
        for i,c in enumerate(doc.cells):
            c.id=f'{label}-{arm}-{i}'
            if c.cell_type=='code':
                assert not c.outputs and c.execution_count is None
                compile(c.source,name,'exec')
        assert 'ROOT=find_v2(' in doc.cells[2].source and "'-seed17'" in doc.cells[2].source
        assert "'--seed','17'" in doc.cells[3].source and "'--epochs','35'" in doc.cells[3].source
        assert str(PARAMS[arm]) in doc.cells[4].source and loss_keys in doc.cells[4].source
        nb.validate(doc)
        nb.write(doc,BASE/'notebooks'/(name+'.ipynb'))
        print(name)
HASHES = {'scripts/release_checks.py': '7ff1db982bbfff95c2482195beb19980ce834c7e25bbf58ad5ea095ef8a67190', 'scripts/v2_split.py': '3dc2f5b0eef83e2c2f4ce58841f4efc9ec1ba145fdd8047ccae2e2194544bab8', 'scripts/train_baseline.py': 'b128f8f9b34eab2947219a86db16af3ba259c0acfb173e9e2b7ad07d67f07ac9', 'scripts/train_pilot.py': '7edc230123f452c4029c7116dfa69de819d05b580521c39aaa19b009843fad92'}
if __name__=='__main__':build()
