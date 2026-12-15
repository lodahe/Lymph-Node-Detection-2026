from idc_index import IDCClient
c = IDCClient()
df = c.sql_query("""SELECT SeriesInstanceUID FROM index
                    WHERE collection_id = 'ct_lymph_nodes'
                      AND PatientID LIKE 'MED_LYMPH%' AND Modality = 'CT'""")
print(len(df))   # should be 90
c.download_from_selection(downloadDir=r"E:\Users\yzh5474\LNDetection_2026\data\raw\nih_ctln\dicom",
                          seriesInstanceUID=list(df.SeriesInstanceUID),
                          dirTemplate="%PatientID")