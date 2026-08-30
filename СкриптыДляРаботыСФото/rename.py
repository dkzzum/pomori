import os

ldir = os.listdir('test/')
print(ldir)

template = "New_name"
for file_index in range(len(ldir)):
    try:
        name = ldir[file_index].split('.')
        new_name = template + f'_{file_index}.' + name[1]
        print(new_name)
        os.rename('test/' + ldir[file_index], 'test/' + new_name)
    except:
        print(f'Не удалось переминовать файл {ldir[file_index]}')

