"""Regression tests for crop localization and CPU table baselines."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf as fitz

from tabulus.evaluation.table_baselines import (
    locate_crop, extract_pdf_grid, mineru_bbox, match_regions, iou,
)


class TestTableBaselines(unittest.TestCase):
    def test_native_bbox_and_one_to_one_alignment(self):
        page = fitz.Rect(0,0,600,800)
        self.assertEqual(mineru_bbox([100,100,900,900],page),(60,80,540,720))
        self.assertIsNone(mineru_bbox([100,100,100,900],page))
        gold = [(1,(0,0,100,100)),(1,(100,0,200,100)),(2,(0,0,100,100))]
        native = [(1,(0,0,100,100)),(1,(110,0,200,100)),(3,(0,0,100,100))]
        result = match_regions(gold,native)
        self.assertEqual({i:j for i,(j,_) in result.items()},{0:0,1:1})
        self.assertAlmostEqual(result[1][1],.9)
        self.assertAlmostEqual(iou((0,0,2,2),(1,0,3,2)),1/3)
        self.assertEqual(len(match_regions([gold[0],gold[0]],[native[0]])),1)

    def test_native_text_extraction_from_rotated_and_upright_crop(self):
        with TemporaryDirectory() as temp:
            with fitz.open() as pdf:
                page=pdf.new_page(width=320,height=260)
                for row,line in enumerate((("Header","Value"),("alpha","12"),("beta","34"),("gamma","56"))):
                    for col,value in enumerate(line):
                        page.insert_text((50+150*col,50+40*row),value,fontsize=12)
                page.insert_text((5,240),"OUTSIDE",fontsize=12)
                # A rotated source page with vertical text in its unrotated
                # coordinate system but upright display (as in the ALD PDF).
                rotated_pdf=fitz.open()
                rotated_page=rotated_pdf.new_page(width=260,height=320)
                rotated_page.show_pdf_page(rotated_page.rect,pdf,0,rotate=90)
                rotated_page.set_rotation(90)
                for source in (page,rotated_page):
                    with self.subTest(rotation=source.rotation):
                        rotation=source.rotation
                        r=fitz.Rect(30,25,280,190)
                        path=Path(temp)/f"crop{rotation}.png"
                        source.get_pixmap(matrix=fitz.Matrix(2,2),clip=r,colorspace=fitz.csGRAY).save(path)
                        located=locate_crop(source,path)
                        self.assertTrue(all(abs(a-b)<=1 for a,b in zip(located.bbox,r)))
                        self.assertGreater(located.correlation,.95)
                        rows,meta=extract_pdf_grid(source,located)
                        values=" ".join(cell for row in rows for cell in row)
                        self.assertIn("alpha",values)
                        self.assertIn("56",values)
                        self.assertNotIn("OUTSIDE",values)
                        self.assertEqual(source.rotation,rotation)
                        self.assertGreater(meta["text_characters"],0)
                rotated_pdf.close()



if __name__=="__main__":
    unittest.main()
