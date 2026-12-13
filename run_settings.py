"""Default settings and source hashes."""
import hashlib
import inspect
import json
from functools import lru_cache
from pathlib import Path
from algorithms import craft, music, rmclean, rmmp
from algorithms.settings import PACKAGE_VERSION, SIMULATION, PRECISION_POLICY


def effective_settings():
    methods={name:{key:parameter.default for key,parameter in inspect.signature(module.estimate).parameters.items()
                  if parameter.default is not inspect.Parameter.empty}
             for name,module in [('RM-MP',rmmp),('RM-MUSIC',music),('RM-CLEAN',rmclean),('CRAFT',craft)]}
    return dict(package_version=PACKAGE_VERSION, simulation=SIMULATION,
                estimator_defaults=methods, precision_policy=PRECISION_POLICY,
                scoring='Maximum-cardinality, minimum-distance matching.',
                craft_budget='Iteration limit')


def source_hashes():
    root=Path(__file__).resolve().parent
    files=list(root.glob('*.py'))+list((root/'algorithms').rglob('*.py'))
    return {path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}


@lru_cache(maxsize=1)
def source_fingerprint():
    return hashlib.sha256(json.dumps(source_hashes(), sort_keys=True).encode('utf-8')).hexdigest()


if __name__ == '__main__':
    print(json.dumps(effective_settings(), indent=2))
