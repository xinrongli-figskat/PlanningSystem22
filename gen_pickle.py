import pickle
import SimpleITK as sitk
from pydicom import dcmread
import pyvista as pv

import PySimpleGUI as sg
sg.set_options(font='微软雅黑 12')

# ----------- Create the 3 layouts this Window will display -----------
layout1 = [[sg.Text('导入影像')],
           [sg.Input(), sg.FolderBrowse(key='-DCMBROWSE-')],
           [sg.Button('导入序列', key='-IMPORTDCM-')]]

layout2 = [[sg.Text('导入椎体模型')],
           [sg.Input(), sg.FileBrowse(file_types=(
               ('L3 Bone Model', '*.stl'),), key='-BONEBROWSE-')],
           [sg.Button('导入椎体', key='-IMPORTBONE-')]]

layout3 = [[sg.Text('导入螺钉模型')],
           [sg.Input(), sg.FileBrowse(file_types=(
               ('Screw Model', '*.stl'),), key='-SCREWBROWSE-')],
           [sg.Button('导入螺钉', key='-IMPORTSCREW-')]]

# ----------- Create actual layout using Columns and a row of Buttons
layout = [[sg.Column(layout1, key='-COL1-'), sg.Column(layout2, visible=False, key='-COL2-'), sg.Column(layout3, visible=False, key='-COL3-')],
          [sg.Button('下一页', key='-NEXT-'), sg.Button('导出数据', visible=False, key='-EXPORT-'), sg.Button('Exit')]]

window = sg.Window('数据整合工具', layout)

layout = 1  # The currently visible layout
sitk_image = None
bone_model_data = None
screw_model_data = None
metaData = []

while True:
    event, values = window.read()
    print(event)
    if event in (None, 'Exit'):
        break
    if event == '-NEXT-':
        window[f'-COL{layout}-'].update(visible=False)
        layout = layout + 1 if layout < 3 else 1
        window[f'-COL{layout}-'].update(visible=True)
    if event == '-IMPORTDCM-' and values['-DCMBROWSE-'] != '':
        path = values['-DCMBROWSE-']
        imgReader = sitk.ImageSeriesReader()
        series_IDs = imgReader.GetGDCMSeriesIDs(path)
        if len(series_IDs) == 0:
            sg.popup("未找到影像序列，请检查目录")
            continue
        series_file_names = imgReader.GetGDCMSeriesFileNames(
            path, series_IDs[0])
        # 生成 MetaData
        ds = dcmread(series_file_names[0])
        # Check if Attribute presents
        StudyDate = ds.StudyDate if hasattr(ds, 'StudyDate') else ''
        PatientName = ds.PatientName if hasattr(
            ds, 'PatientName') else ''
        RequestedProcedureDescription = ds.RequestedProcedureDescription if hasattr(
            ds, 'RequestedProcedureDescription') else ''
        Modality = ds.Modality if hasattr(ds, 'Modality') else ''
        ImagesInAcquisition = ds.ImagesInAcquisition if hasattr(
            ds, 'ImagesInAcquisition') else len(series_file_names)
        PatientSex = ds.PatientSex if hasattr(ds, 'PatientSex') else ''
        PatientBirthDate = ds.PatientBirthDate if hasattr(
            ds, 'PatientBirthDate') else ''
        PatientID = ds.PatientID if hasattr(ds, 'PatientID') else ''
        SeriesInstanceUID = ds.SeriesInstanceUID if hasattr(
            ds, 'SeriesInstanceUID') else ''
        # Check end
        metaData = [StudyDate, PatientName,
                    RequestedProcedureDescription,
                    Modality, ImagesInAcquisition,
                    PatientSex, PatientBirthDate,
                    PatientID, SeriesInstanceUID, 'root']
        # 通过之前获取到的序列的切片路径来读取该序列
        sliceLocationArray = []
        for idx, dcm_path in enumerate(series_file_names):
            ds = dcmread(dcm_path, stop_before_pixels=True)
            sliceLocation = ds.SliceLocation if hasattr(
                ds, 'SliceLocation') else '0.0'
            sliceLocationArray.append((idx, float(sliceLocation)))
        sortedLocationArray = sorted(sliceLocationArray, key=lambda x: x[1])
        sortedPath = []
        for loc in sortedLocationArray:
            sortedPath.append(series_file_names[loc[0]])
        imgReader.SetFileNames(sortedPath)
        # 获取该序列对应的3D图像
        sitk_image = imgReader.Execute()
        sg.popup("影像导入成功")
    if event == '-IMPORTBONE-' and values['-BONEBROWSE-'] != '':
        path = values['-BONEBROWSE-']
        bone_model_data = pv.read(path)
        sg.popup("椎体导入成功")
    if event == '-IMPORTSCREW-' and values['-SCREWBROWSE-'] != '':
        path = values['-SCREWBROWSE-']
        screw_model_data = pv.read(path)
        sg.popup("螺钉导入成功")
    if sitk_image != None and bone_model_data != None and screw_model_data != None:
        window['-EXPORT-'].update(visible=True)
    if event == '-EXPORT-':
        filename = sg.popup_get_file(
            '', save_as=True, no_window=True, file_types=(("Pickle Format", "*.pkl"),))
        print(filename)
        if filename == '':
            continue
        with open(filename, 'wb') as f:
            pickle.dump([sitk_image, bone_model_data,
                        metaData, screw_model_data], f)
        sg.popup("数据导出成功")
window.close()
