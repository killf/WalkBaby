"""本仓库的 pytest 入口。

仓库里只放源码、不放构建产物，所以测试不能留下 ``__pycache__``。``sys.dont_write_bytecode``
在 pytest 导入我们的任何东西之前就设好了，因此本仓库写的文件都不会被字节编译。
"""

import sys

sys.dont_write_bytecode = True
