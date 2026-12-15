"""Stop the rebuild when a source tree does not carry the code that produced the deployed tables.

Prints and asserts the two code fingerprints of a tree: featurize.code_md5() (the feature modules, recorded in every table's
.fcfg.json) and featurize.gen_code_md5() (the generator modules, recorded in every stage-B table's .gencfg.json). With --stageb it
also checks the generator record of a fitted stage-B model. These are the checks of work/run_rebuild_v13.sh:26-31 and
work/package_v13t.sh:11-19 in one place, so a failed check stops the driver instead of only reaching a log.

Usage, from the project root (or pass --root, or set CASMI_ROOT):
    .venv_msp/bin/python -I -B repro/assert_code.py --tree src_v13 --feature e49881ae8db9fe3e81c1ed9f46a46853 --gen 62c0008e867d758ac968365c57b49d70
    .venv_msp/bin/python -I -B repro/assert_code.py --tree src_v13t --feature ... --gen ... --stageb work/rankerB2_v13_noc3l/features.json

-B keeps the interpreter from writing .pyc files into the source tree. Reads only; writes nothing.
"""
import argparse, json, os, sys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tree', required=True, help='source tree under the root')
    p.add_argument('--feature', required=True, help='expected featurize.code_md5()')
    p.add_argument('--gen', required=True, help='expected featurize.gen_code_md5()')
    p.add_argument('--stageb', default='', help='features.json of a fitted stage-B model: its generator record must match --gen and the deployed settings')
    p.add_argument('--root', default=os.environ.get('CASMI_ROOT') or os.getcwd(), help='project root (default: env CASMI_ROOT, else the current directory)')
    a = p.parse_args()
    os.chdir(a.root)
    sys.path.insert(0, os.path.join(a.root, a.tree))
    import featurize as F
    c, g = F.code_md5(), F.gen_code_md5()
    print(a.tree, 'feature code', c, '| generator', g, flush=True)
    assert c == a.feature, f'feature code {c} != {a.feature}'
    assert g == a.gen, f'generator code {g} != {a.gen}'
    if a.stageb:
        cfg = json.load(open(a.stageb))['gen']
        assert cfg['GEN_CODE'] == g, (cfg['GEN_CODE'], g)
        assert cfg['GEN_DBPAR_SCORE'] == 'lgb' and cfg['GEN_DBPAR'] == '80' and cfg['GEN_DBPAR_EDIT'] == '100' and cfg['GEN_KEEP_DB'] == '150', cfg
        print('generator config ok', cfg, flush=True)


if __name__ == '__main__':
    main()
