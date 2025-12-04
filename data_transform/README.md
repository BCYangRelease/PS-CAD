### data_transform代码使用顺序
1.根据SkexGen的办法，将DeepCAD中cad_json中的文件转换成cad_norm

2.根据HNC-CAD的办法，将cad_norm中的obj文件转换成extrude和sketch vector文件，保存成pkl

3.根据HNC-CAD的办法，给train.pkl文件进行deduplicate，获得我们用的训练train_deduplicate.pkl文件

4.利用HNC-CAD获得的pkl文件，将param.obj render成stl文件,使用data_aligned_obj2stl.py，

5.使用data_stl2pc_h5.py，将stl处理成pcd和h5文件，(将pcd进行random sampling + KNN)，这样做基本可以和fps sampling的方式等同；
使用data_stl2pc_h5_tvtsplit.py，获得理想的训练数据子集（数据的id保存到了一个txt文件中）
使用convert_item2chunk_h5.py，将分块的h5文件合并成一个整体文件

6.调用data_prompt_sampling.py，获得 prompt

7.调用data_pcd_retain_label.py，获得 retain_label

8.调用data_boolean_dec.py，获得Boolean operation decoder所需要的训练数据