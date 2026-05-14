from setuptools import setup
from setuptools.dist import Distribution
import os


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


def get_version_from_conan_package():
    # 通过环境变量获取版本号（在 package.sh 中设置）
    return os.environ.get("CONAN_PACKAGE_VERSION", "0.3.0")


# 源码布局：__init__.py / _core.so 与 setup.py 同目录，需把包名映射到当前目录，
# 否则 find_packages() 为空，会打出几百字节的无效 wheel。
setup(
    name="ik_solver",
    version=get_version_from_conan_package(),
    packages=["ik_solver"],
    package_dir={"ik_solver": "."},
    install_requires=[
        "numpy",
    ],
    author="Wang Wenhao",
    author_email="wangwenhao@agibot.com",
    description="Inverse Kinematics Solver Python Package",
    include_package_data=True,
    distclass=BinaryDistribution,
    package_data={
        "ik_solver": [
            "*.so*",
            "*.pyd",
            "config/**/*",
            "lib/**/*.so*",
            "lib/**/*.dylib*",
        ],
    },
    zip_safe=False,
)
