"""Download pinned public research dependencies or check cached copies offline."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parent
REV = '57e5ef4ba302fcf144c024d9c693f4817d6d1c08'
URL = 'https://codeload.github.com/Jingfeng-LU/Deep-Ultrafast-Echocardiography/zip/'+REV
FILES = {
    'LICENSE':'066f2b9d92772a31062d4012903e2015bfdeed8c',
    'model/model.onnx':'16560de9a9adaf1a97e2acc678fe1bd7098e0d30',
    'data/data_iq_3dw.h5':'9f65b5be9bb20eb846e48f4477965d1482ca0778',
    'data/data_iq_ref.h5':'c3d9810682a2d614c6781e77e58a66f364f78482',
    'data/grid_x.h5':'507e7a4ca4461e397bb051a002f424b268b95de6',
    'data/grid_z.h5':'0a60a74b891b3ea7ac8601623d7c0e013af769e9',
}
WHEEL = 'pymust-0.1.9-py3-none-any.whl'
MUST = 'https://files.pythonhosted.org/packages/b0/d2/3de5405f3633e852a21c13bf17ffc879b06e93611e0345a552537e3b24a8/'+WHEEL


def download(url):
    with urlopen(url, timeout=120) as response:
        return response.read()


def save(path, data, digest, git=False):
    actual = (hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
              if git else hashlib.sha256(data).hexdigest())
    if actual != digest:
        raise ValueError(f'Unexpected hash for {path.name}')
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    print('Verified',path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['author','simulator','all'], default='all')
    options = parser.parse_args()
    if options.only != 'simulator':
        archive = None
        for name, digest in FILES.items():
            dest = ROOT/'author'/name
            if dest.exists():
                data = dest.read_bytes()
            else:
                if archive is None:
                    archive = zipfile.ZipFile(BytesIO(download(URL)))
                data = archive.read('Deep-Ultrafast-Echocardiography-'+REV+'/'+name)
            save(dest,data,digest,git=True)
        model = (ROOT/'author/model/model.onnx').read_bytes()
        if hashlib.sha256(model).hexdigest() != '1313b3c5632f6d437ebc3b741e58af402609357edc90762162757411e16251a6':
            raise ValueError('Invalid ONNX digest')
    if options.only != 'author':
        dest = ROOT/'vendor'/WHEEL
        save(dest,dest.read_bytes() if dest.exists() else download(MUST),
             '9151727ae9a61d14fc3f2577192b09f2da1c7fd2e0e14f5300cd8d1597cf3392')


if __name__ == '__main__':
    main()
