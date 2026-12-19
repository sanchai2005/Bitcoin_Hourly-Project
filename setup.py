from setuptools import find_packages, setup
from typing import List

HYPHEN_E_DOT = '-e .'

def get_requirements(file_path: str) -> List[str]:
    """
    ฟังก์ชันอ่านไฟล์ requirements.txt
    - ตัดช่องว่างและ newline
    - ข้ามบรรทัดที่เป็น comment (#) และบรรทัดว่าง
    - เอา '-e .' ออกจากการ install_requires
    """
    requirements = []
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines:
            req = line.strip()
            # ข้ามบรรทัดว่าง หรือบรรทัดคอมเมนต์
            if not req or req.startswith('#'):
                continue
            if req == HYPHEN_E_DOT:
                continue
            requirements.append(req)
            
    return requirements


setup(
    name='BTCproject',
    version='0.0.1',
    author='sanchai',
    author_email='sanchaileo1234@gmail.com',
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt'),
)
