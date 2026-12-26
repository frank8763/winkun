# T1192-S 主评分入口故障

原登记 52120ddc3ff70c9143509283b0aca5f76fb4be43fe9d6b4498aadda7dcff8c55 的预测封存、CHECK、实收独审均已完成，禁止重复。主评分首次派发在 t1192s_batch.py 第 16 行因局部变量 start 遮蔽入口函数发生 UnboundLocalError，未进入 start，未产生 MAIN_IDENTITY、未读评分输入或实收轨迹。保留 MAIN_START 和 FAILURE_1797750300196983207.json。仅将四处局部变量引用从 start 更名为 base_margin，核文件其余字节不变。单独记录入口失败和实际派发数。五锁内续接原登记，限首次进入 MAIN 评分和原 RESULT 各一次，原秒数、行数、算法、门、折、容量不变，禁止重复既有工作。独立续接入口只接受这一已知失败的精确 SHA 和前四项已完成的摘要，若出现新增失败即停。保留失败原件入最终清单。无训练。
