import os

path = 'Фото для датастеа/'

files_name = os.listdir(path)
towers_list = []

for fname in files_name:
    name_split = fname.split('_')
    tower_id = fname.split('_')[:-2] if len(name_split) > 3 else fname.split('_')[:-1]

    towers_list.append('-'.join(tower_id) + '\n')

with open('towers.txt', 'w+', encoding='utf-8') as f:
    for tower_id in sorted(set(towers_list)):
        f.writelines(tower_id)
    