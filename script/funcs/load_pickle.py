import pickle
import PySimpleGUI as sg
filename = sg.popup_get_file('',no_window=True,file_types=(("Pickle Format", "*.pkl"),))
if filename == '':
    exit(0)
with open(filename,'rb') as f:
    [img,bone,meta,screw] = pickle.load(f)
    print(type(img))
    print(type(bone))
    print(type(screw))
    print(meta)