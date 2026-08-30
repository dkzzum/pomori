import os

ldir = os.listdir('/Users/danila/PycharmProjects/DIPLOM/pomorcom/datasets/Для сегментации /промежуточная')
print(ldir)

template = "МТС_11_00523_2025"
for file_index in range(len(ldir)):
    try:
        name = ldir[file_index].split('.')
        new_name = template + f'_{file_index}.' + name[1]
        print(new_name)
        os.rename('/Users/danila/PycharmProjects/DIPLOM/pomorcom/datasets/Для сегментации /промежуточная/' + ldir[file_index], '/Users/danila/PycharmProjects/DIPLOM/pomorcom/datasets/Для сегментации /промежуточная/' + new_name)
    except:
        print(f'Не удалось переминовать файл {ldir[file_index]}')

