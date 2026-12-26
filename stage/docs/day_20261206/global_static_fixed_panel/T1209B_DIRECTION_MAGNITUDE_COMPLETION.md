# T1209B 折2后段方向错判与幅度过大接续

继承 T1209/T1209A 的固定协议。T1209 和 T1209A 的登记、失败栈和未执行原件保持不动。仅修正 T1208 封存数组的角色文件名映射，COLD 使用 INDEPENDENT_target/classes，MAIN 使用 MAIN_target/classes。科学定义、分组、输入、阈值、误差分解和保护门完全不变。只读既有封存件，不读新日志、不重新预测、不拟合、不训练。CPU 独审先于 GPU 主算，逐项差值≤1e-9。Actor NO-GO。
