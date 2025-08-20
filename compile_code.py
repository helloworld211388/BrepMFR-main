import os
import sys


def write_py_files_to_txt(root_folder, output_txt_path, exclude_filename=None):
    """
    递归地将指定文件夹下所有py文件的内容追加写入一个txt文件，并可排除特定文件。

    :param root_folder: 要遍历的根文件夹路径。
    :param output_txt_path: 输出的txt文件名。
    :param exclude_filename: 要排除的文件名（例如脚本自身）。
    """
    # 检查目标文件夹是否存在
    if not os.path.isdir(root_folder):
        print(f"错误：指定的文件夹 '{root_folder}' 不存在或不是一个目录。")
        return

    print(f"开始扫描文件夹: '{root_folder}'")
    print(f"结果将保存到: '{output_txt_path}'")
    if exclude_filename:
        print(f"将排除文件: '{exclude_filename}'")

    file_count = 0
    with open(output_txt_path, 'w', encoding='utf-8') as outfile:
        outfile.write(f"Python 源代码汇总\n")
        outfile.write(f"来源文件夹: {os.path.abspath(root_folder)}\n")
        outfile.write("=" * 50 + "\n\n")

        for dirpath, _, filenames in os.walk(root_folder):
            for filename in filenames:
                # 检查是否是py文件，并且不是要排除的文件
                if filename.endswith(".py") and filename != exclude_filename:
                    file_full_path = os.path.join(dirpath, filename)
                    # 使用相对路径，使得结构更清晰
                    relative_path = os.path.relpath(file_full_path, root_folder)

                    print(f"正在处理文件: {relative_path}")
                    file_count += 1

                    # 写入文件信息
                    outfile.write(f"文件: {filename}\n")
                    outfile.write(f"路径: {relative_path}\n")
                    outfile.write("-" * 50 + "\n")

                    # 写入文件内容
                    try:
                        with open(file_full_path, 'r', encoding='utf-8') as infile:
                            outfile.write(infile.read())
                            outfile.write("\n\n" + "=" * 50 + "\n\n")
                    except Exception as e:
                        outfile.write(f"!!! 读取文件出错: {e} !!!\n\n" + "=" * 50 + "\n\n")

    if file_count > 0:
        print(f"\n成功！共 {file_count} 个Python文件内容已写入到 '{output_txt_path}'")
    else:
        print(f"\n操作完成，但在 '{root_folder}' 中未找到任何需要处理的.py文件。")


if __name__ == "__main__":
    # --- 请在这里修改您要扫描的文件夹路径 ---
    # 您可以使用相对路径或绝对路径
    # 示例:
    # TARGET_FOLDER_PATH = './my_project' # 相对路径，表示当前目录下的 my_project 文件夹
    # TARGET_FOLDER_PATH = 'C:/Users/YourName/Documents/MyProject' # Windows 绝对路径
    # TARGET_FOLDER_PATH = '/home/user/my_project' # Linux/Mac 绝对路径
    TARGET_FOLDER_PATH = 'C:\\Users\\MR\\Desktop\\BrepMFR-main\\newcode'  # <--- 修改这里！ './' 表示当前文件夹

    # --- 输出文件名，可以自定义 ---
    OUTPUT_FILENAME = "revise_code.txt"

    # --- 自动获取脚本自身的文件名以进行排除 ---
    # 如果此脚本是通过pyinstaller等工具打包成exe的，则下面的逻辑需要调整
    # 但对于直接运行 .py 文件，这是最可靠的方式
    try:
        script_name_to_exclude = os.path.basename(__file__)
    except NameError:
        script_name_to_exclude = None
        print("警告：无法确定脚本自身文件名，将不会执行排除。")

    # 调用主函数
    write_py_files_to_txt(TARGET_FOLDER_PATH, OUTPUT_FILENAME, script_name_to_exclude)