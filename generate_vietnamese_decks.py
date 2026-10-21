#!/usr/bin/env python3
"""
Generate two separate Vietnamese presentations:
1. C_MAPSS_Phat_Hien_Bat_Thuong_Dong_Co.pptx (Folder 6)
2. N_CMAPSS_Phat_Hien_Bat_Thuong_Dong_Co.pptx (Folder 17)

Key Constraints:
- Language: Vietnamese (Tiếng Việt).
- Font: Times New Roman strictly across all elements.
- No empirical test results / benchmark numbers reported. Focus on data summary, physical reasoning, GMM-EM algorithm (CS229 notes), and expected results.
- Only use figures that appear in the papers and data summary in the folder.
- Simple, clean, clear layout.
"""

import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

FONT = "Times New Roman"

# Palette
NAVY_DARK = RGBColor(16, 32, 54)        # Tiêu đề chính
SLATE_GRAY = RGBColor(70, 80, 95)       # Tiêu đề phụ / Chú thích
BODY_TEXT = RGBColor(30, 30, 30)        # Nội dung chính
ACCENT_RED = RGBColor(150, 30, 30)      # Điểm nhấn / Mục theo dõi
BG_CARD = RGBColor(246, 248, 251)       # Nền khối thẻ
BORDER_COLOR = RGBColor(210, 218, 226)  # Viền nhẹ
WHITE = RGBColor(255, 255, 255)
HEADER_BG = RGBColor(228, 235, 244)     # Tiêu đề bảng

def add_slide_header(slide, title_text, tracker_text):
    """Header chuẩn hóa cho từng slide."""
    t_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.733), Inches(0.3))
    tf = t_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    p0.text = tracker_text.upper()
    p0.font.name = FONT
    p0.font.size = Pt(11)
    p0.font.bold = True
    p0.font.color.rgb = ACCENT_RED
    for r in p0.runs:
        r.font.name = FONT
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = ACCENT_RED

    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.733), Inches(0.65))
    tf_t = title_box.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_right = tf_t.margin_top = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    p_t.text = title_text
    p_t.font.name = FONT
    p_t.font.size = Pt(22)
    p_t.font.bold = True
    p_t.font.color.rgb = NAVY_DARK
    for r in p_t.runs:
        r.font.name = FONT
        r.font.size = Pt(22)
        r.font.bold = True
        r.font.color.rgb = NAVY_DARK

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.38), Inches(11.733), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER_COLOR
    line.line.color.rgb = BORDER_COLOR

def create_card(slide, left, top, width, height, bg=BG_CARD, border=BORDER_COLOR):
    """Tạo khối nền viền bo chuẩn."""
    card = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg
    card.line.color.rgb = border
    card.line.width = Pt(1)
    return card

def add_fitted_image(slide, image_path, target_left, target_top, max_w, max_h, caption=None):
    """Chèn hình ảnh giữ nguyên tỷ lệ và thêm chú thích."""
    if not os.path.exists(image_path):
        print(f"Warning: Không tìm thấy ảnh {image_path}")
        return None
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
    aspect = orig_w / orig_h
    w = max_w
    h = w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect
    actual_left = target_left + (max_w - w) / 2
    actual_top = target_top + (max_h - h) / 2
    pic = slide.shapes.add_picture(image_path, actual_left, actual_top, w, h)
    if caption:
        cap_box = slide.shapes.add_textbox(target_left, target_top + max_h + Inches(0.06), max_w, Inches(0.35))
        tf_cap = cap_box.text_frame
        tf_cap.word_wrap = True
        tf_cap.margin_left = tf_cap.margin_right = tf_cap.margin_top = tf_cap.margin_bottom = 0
        p_cap = tf_cap.paragraphs[0]
        p_cap.text = caption
        p_cap.font.name = FONT
        p_cap.font.size = Pt(10)
        p_cap.font.italic = True
        p_cap.font.color.rgb = SLATE_GRAY
        p_cap.alignment = PP_ALIGN.CENTER
        for r in p_cap.runs:
            r.font.name = FONT
            r.font.size = Pt(10)
            r.font.italic = True
            r.font.color.rgb = SLATE_GRAY
    return pic

def format_paragraph(p, text, size=13, bold=False, italic=False, color=BODY_TEXT, space_after=6):
    """Định dạng đoạn văn bản chuẩn Times New Roman."""
    p.text = text
    p.font.name = FONT
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.italic = italic
    p.font.color.rgb = color
    p.space_after = Pt(space_after)
    for r in p.runs:
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color

def enforce_times_new_roman(presentation):
    """Duyệt đệ quy đảm bảo 100% phần tử đều dùng Times New Roman."""
    for slide in presentation.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    p.font.name = FONT
                    for r in p.runs:
                        r.font.name = FONT
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        for p in cell.text_frame.paragraphs:
                            p.font.name = FONT
                            for r in p.runs:
                                r.font.name = FONT


# =============================================================================
# PRESENTATION 1: NASA C-MAPSS (Folder 6)
# =============================================================================
def build_cmapss_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Slide 1: Trang tiêu đề
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY_DARK
    bg1.line.color.rgb = NAVY_DARK

    t_box = s1.shapes.add_textbox(Inches(1.2), Inches(1.8), Inches(11.0), Inches(3.4))
    tf1 = t_box.text_frame
    tf1.word_wrap = True

    p0 = tf1.paragraphs[0]
    format_paragraph(p0, "PHÁT HIỆN BẤT THƯỜNG TRÊN ĐỘNG CƠ MÁY BAY", size=34, bold=True, color=WHITE, space_after=14)

    p1 = tf1.add_paragraph()
    format_paragraph(p1, "Học Không Giám Sát Với Mô Hình Hỗn Hợp Gaussian (GMM) và Thuật Toán EM", 
                     size=19, color=RGBColor(210, 225, 245), space_after=20)

    p2 = tf1.add_paragraph()
    format_paragraph(p2, "Phân Tích Chuyên Sâu Bộ Dữ Liệu NASA C-MAPSS (Folder 6)", 
                     size=15, italic=True, color=RGBColor(175, 195, 220), space_after=28)

    sub_box = s1.shapes.add_textbox(Inches(1.2), Inches(5.4), Inches(11.0), Inches(1.2))
    tf_sub = sub_box.text_frame
    ps1 = tf_sub.paragraphs[0]
    format_paragraph(ps1, "Tóm Tắt Dữ Liệu  •  Cơ Sở Nhiệt Động Học  •  Thuật Toán EM (CS229)  •  Kỳ Vọng Mô Hình", 
                     size=13, bold=True, color=RGBColor(220, 230, 245), space_after=6)
    ps2 = tf_sub.add_paragraph()
    format_paragraph(ps2, "Phông chữ: Times New Roman  |  Trình bày giản dị, súc tích, không ngôn từ hoa mỹ", 
                     size=11, italic=True, color=RGBColor(160, 180, 205))

    # Slide 2: Tổng quan bài toán giám sát sức khỏe động cơ
    s2 = prs.slides.add_slide(blank_layout)
    add_slide_header(s2, "Tổng Quan: Giám Sát Sức Khỏe Động Cơ Turbofan", "Đặt Vấn Đề")

    create_card(s2, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b2_l = s2.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf2_l = b2_l.text_frame
    tf2_l.word_wrap = True
    format_paragraph(tf2_l.paragraphs[0], "Thách Thức Thực Tế Trong Vận Hành Hàng Không", size=15, bold=True, color=NAVY_DARK, space_after=10)

    bullets_2l = [
        ("Tài sản có độ rủi ro cao:", " Động cơ tuabin phản lực vận hành dưới điều kiện khắc nghiệt về nhiệt độ, áp suất và tốc độ quay. Sự cố hỏng hóc trong chuyến bay đe dọa trực tiếp an toàn hàng không và gây tốn kém chi phí đột xuất."),
        ("Thiếu dữ liệu sự cố khi huấn luyện:", " Trong thực tế, các hãng hàng không tiến hành bảo dưỡng định kỳ trước khi động cơ hỏng hóc nghiêm trọng. Do đó, hầu như không có dữ liệu sự cố (dữ liệu bất thường) trong tập huấn luyện."),
        ("Yêu cầu bài toán không giám sát:", " Mô hình phải được huấn luyện thuần túy trên các chu kỳ bay bình thường (lành mạnh), tự học phân bố chuẩn mực mà không cần nhãn bất thường."),
        ("Cảnh báo sớm mang tính hành động:", " Mục tiêu cốt lõi là đưa ra cảnh báo trước nhiều chu kỳ bay để bộ phận kỹ thuật kịp thời lập lịch kiểm tra, thay thế linh kiện tại xưởng.")
    ]
    for h, txt in bullets_2l:
        p = tf2_l.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=12, space_after=7)

    create_card(s2, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b2_r = s2.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf2_r = b2_r.text_frame
    tf2_r.word_wrap = True
    format_paragraph(tf2_r.paragraphs[0], "Định Hướng Giải Pháp Bằng Học Máy", size=15, bold=True, color=NAVY_DARK, space_after=10)

    bullets_2r = [
        ("Ước lượng mật độ đa biến:", " Xây dựng hàm mật độ xác suất liên tục p(x) đại diện cho trạng thái vận hành lành mạnh của động cơ từ dữ liệu đo đạc."),
        ("Mô hình Hỗn hợp Gaussian (GMM):", " Biểu diễn không gian hoạt động bình thường dưới dạng tổng có trọng số của các phân bố chuẩn, phù hợp với các chế độ bay khác nhau."),
        ("Thuật toán Kỳ vọng - Cực đại hóa (EM):", " Tối ưu hóa các tham số phân bố (trọng số, kỳ vọng, hiệp phương sai) theo nguyên lý chặn dưới của bất đẳng thức Jensen."),
        ("Chỉ số bất thường Negative Log-Likelihood:", " Đo lường mức độ bất thường bằng Score(x) = -log p(x). Các trạng thái bình thường có điểm thấp, trong khi suy thoái sẽ làm điểm số tăng vọt vượt ngưỡng.")
    ]
    for h, txt in bullets_2r:
        p = tf2_r.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=12, space_after=7)

    # Slide 3: Cấu trúc động cơ & Các trạm đo cảm biến
    s3 = prs.slides.add_slide(blank_layout)
    add_slide_header(s3, "Cấu Trúc Động Cơ Turbofan & Các Trạm Cảm Biến", "Kiến Trúc Hệ Thống")

    create_card(s3, Inches(0.8), Inches(1.6), Inches(6.2), Inches(5.3))
    add_fitted_image(s3, "presentation_assets/cmapss_engine_schematic.png",
                     Inches(0.9), Inches(1.9), Inches(6.0), Inches(4.3),
                     caption="Hình 1: Sơ đồ cấu trúc động cơ turbofan mô phỏng trong C-MAPSS và các trạm đo khí động học.")

    create_card(s3, Inches(7.3), Inches(1.6), Inches(5.2), Inches(5.3))
    b3 = s3.shapes.add_textbox(Inches(7.5), Inches(1.8), Inches(4.8), Inches(4.9))
    tf3 = b3.text_frame
    tf3.word_wrap = True
    format_paragraph(tf3.paragraphs[0], "Các Trạm Đo Khí Động Học & Cảm Biến Chính", size=15, bold=True, color=NAVY_DARK, space_after=10)

    stations = [
        ("Trạm 2 (Cửa nạp không khí):", " Đo nhiệt độ và áp suất khí nạp đầu vào (T2, P2), phản ánh điều kiện khí quyển môi trường."),
        ("Trạm 21 - 24 (Quạt hút & Máy nén áp thấp - LPC):", " Đo áp suất dòng khí phụ (P21), nhiệt độ và áp suất đầu ra máy nén áp thấp (T24, P24)."),
        ("Trạm 30 (Máy nén áp cao - HPC):", " Đo nhiệt độ (T30) và áp suất tĩnh (Ps30) tại cửa ra máy nén áp cao, phản ánh công nén cốt lõi."),
        ("Trạm 40 (Buồng đốt):", " Nơi phun nhiên liệu (Wf) để duy trì lực đẩy theo yêu cầu điều khiển."),
        ("Trạm 48 - 50 (Tuabin áp cao HPT & Tuabin áp thấp LPT):", " Đo nhiệt độ khí xả tuabin (T48, T50) và tốc độ quay các trục (Nf cho trục quạt, Nc cho trục lõi cao áp).")
    ]
    for h, txt in stations:
        p = tf3.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=12, space_after=7)

    # Slide 4: Tóm tắt bộ dữ liệu NASA C-MAPSS (Folder 6)
    s4 = prs.slides.add_slide(blank_layout)
    add_slide_header(s4, "Tóm Tắt Bộ Dữ Liệu: NASA C-MAPSS (Folder 6)", "Dữ Liệu")

    create_card(s4, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b4_l = s4.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf4_l = b4_l.text_frame
    tf4_l.word_wrap = True
    format_paragraph(tf4_l.paragraphs[0], "Cấu Trúc Dữ Liệu & Quy Mô Thực Nghiệm", size=15, bold=True, color=NAVY_DARK, space_after=8)

    cmapss_specs_vn = [
        ("Nguồn gốc:", " Bộ dữ liệu tiêu chuẩn từ cuộc thi PHM 2008 của NASA Prognostics Center of Excellence (PCoE)."),
        ("Dạng dữ liệu:", " Ảnh chụp rời rạc (snapshot) thu thập 1 lần cho mỗi chu kỳ bay, đo ở chế độ bay hành trình ổn định (cruise)."),
        ("Tập dữ liệu con:", " Gộp 4 cấu hình vận hành (FD001, FD002, FD003, FD004), bao quát từ 1 đến 6 chế độ bay và 1 đến 2 dạng hư hỏng (máy nén HPC và quạt hút)."),
        ("Tổng số quan sát:", " 265.256 chu kỳ bay hoàn chỉnh:"),
        ("  • Tập huấn luyện (Train):", " 80% (212.206 chu kỳ vận hành)"),
        ("  • Tập phát triển (Dev):", " 10% (26.525 chu kỳ vận hành)"),
        ("  • Tập kiểm thử (Test):", " 10% (26.525 chu kỳ vận hành)")
    ]
    for h, txt in cmapss_specs_vn:
        p = tf4_l.add_paragraph()
        format_paragraph(p, f"{h}{txt}", size=12, space_after=5)

    create_card(s4, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b4_r = s4.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf4_r = b4_r.text_frame
    tf4_r.word_wrap = True
    format_paragraph(tf4_r.paragraphs[0], "Không Gian Đặc Trưng & Nhãn Suy Thoái", size=15, bold=True, color=NAVY_DARK, space_after=8)

    cmapss_feats_vn = [
        ("Số chiều đặc trưng (24 kênh):", " Gồm 3 thông số thiết lập bay (Độ cao, Số Mach, Góc bướm ga TRA) và 21 kênh đo cảm biến khí đường dẫn."),
        ("6 Chế độ bay vận hành:", " Động cơ vận hành qua 6 chế độ riêng biệt tạo bởi các tổ hợp độ cao (0 - 42.000 ft), số Mach (0.0 - 0.84) và TRA (20 - 100)."),
        ("Mục tiêu suy thoái (RUL):", " Dữ liệu mô phỏng từ lúc bắt đầu hoạt động đến khi hỏng. Trạng thái sức khỏe được phân chia theo ngưỡng chuyên gia:"),
        ("  • Trạng thái lành mạnh (y = 0):", " Tuổi thọ hữu ích còn lại RUL > 125 chu kỳ."),
        ("  • Trạng thái suy thoái (y = 1):", " RUL <= 125 chu kỳ, hư hỏng cơ khí bắt đầu tích lũy và lan truyền nhanh."),
        ("Đặc tính kỹ thuật:", " Ảnh chụp tĩnh cruise lược bỏ quá trình động học quá độ, kiểm tra năng lực phát hiện bất thường từ giá trị cân bằng.")
    ]
    for h, txt in cmapss_feats_vn:
        p = tf4_r.add_paragraph()
        format_paragraph(p, f"{h}{txt}", size=12, space_after=5)

    # Slide 5: Phân tích đặc trưng PCA & Không gian tiềm ẩn
    s5 = prs.slides.add_slide(blank_layout)
    add_slide_header(s5, "Phân Tích Đặc Trưng PCA Bộ Dữ Liệu C-MAPSS", "Khám Phá Dữ Liệu")

    create_card(s5, Inches(0.8), Inches(1.6), Inches(6.5), Inches(5.3))
    add_fitted_image(s5, "Work on 6.+Turbofan+Engine+Degradation+Simulation+Data+Set/Output/pca_feature_analysis.png",
                     Inches(0.9), Inches(1.75), Inches(6.3), Inches(4.7),
                     caption="Hình 2: Phân tích PCA 6 bảng cho C-MAPSS: Biểu đồ Scree, Biplot cảm biến, 6 cụm chế độ bay và quỹ đạo suy thoái.")

    create_card(s5, Inches(7.5), Inches(1.6), Inches(5.0), Inches(5.3))
    b5 = s5.shapes.add_textbox(Inches(7.7), Inches(1.8), Inches(4.6), Inches(4.9))
    tf5 = b5.text_frame
    tf5.word_wrap = True
    format_paragraph(tf5.paragraphs[0], "Thông Điệp Rút Ra Từ Phân Tích PCA", size=15, bold=True, color=NAVY_DARK, space_after=8)

    pca_insights = [
        ("Nén số chiều hiệu quả:", " Biểu đồ Scree cho thấy PC1 giải thích 82.26% và PC2 giải thích 16.00% phương sai. Như vậy, chỉ 2 thành phần chính đã giữ lại 98.26% tổng phương sai vận hành."),
        ("Ý nghĩa vật lý của trục PCA:", " Trục PC1 phản ánh các cảm biến nhiệt độ và áp suất khí xả (s_4, s_9, s_11, s_17). Trục PC2 phản ánh thiết lập bay và tốc độ quay trục (setting_1, s_13, s_19)."),
        ("Sự phân tách 6 cụm chế độ bay:", " 6 chế độ vận hành tự nhiên tách thành 6 cụm rõ rệt trên mặt phẳng tiềm ẩn 2D, chứng minh dữ liệu có tính đa phương thái rất mạnh."),
        ("Quỹ đạo lệch pha khi hỏng:", " Khi theo dõi vòng đời động cơ từ chu kỳ 1 đến hỏng, điểm dữ liệu dịch chuyển dần ra khỏi vùng bao của trạng thái lành mạnh ban đầu.")
    ]
    for h, txt in pca_insights:
        p = tf5.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=11.5, space_after=6)

    # Slide 6: Tại sao dữ liệu này dùng để phát hiện bất thường?
    s6 = prs.slides.add_slide(blank_layout)
    add_slide_header(s6, "Cơ Sở Nhiệt Động Học Để Phát Hiện Bất Thường", "Cơ Sở Vật Lý")

    cards_s6 = [
        ("1. Cơ Chế Suy Thoái Cơ Khí", [
            "Các bộ phận cốt lõi (máy nén HPC, tuabin HPT) chịu mài mòn ma sát, xói mòn khí động và biến dạng nhiệt.",
            "Suy thoái dẫn đến suy giảm hiệu suất đoạn nhiệt (adiabatic efficiency) và suy giảm lưu lượng dòng khí (flow capacity).",
            "Các hao hụt này xảy ra bên trong buồng kín động cơ và không thể đo đạc trực tiếp khi máy bay đang hoạt động."
        ], Inches(0.8), Inches(1.6), Inches(3.7), Inches(5.3)),

        ("2. Phản Ứng Bù Của Khí Đường Dẫn", [
            "Hệ thống điều khiển động cơ (FADEC) tự động tăng phun nhiên liệu (Wf) để bù đắp tổn thất hiệu suất, duy trì lực đẩy.",
            "Lượng nhiên liệu tăng làm nhiệt độ buồng đốt và nhiệt độ khí xả tuabin (T50 / EGT) tăng cao hơn mức chuẩn.",
            "Tỷ số áp suất (Ps30/P21) và tốc độ quay trục (Nc, Nf) cũng lệch khỏi đường cong cân bằng nhiệt động học chuẩn mực."
        ], Inches(4.8), Inches(1.6), Inches(3.7), Inches(5.3)),

        ("3. Chuẩn Hóa Zero-Leakage", [
            "Các chu kỳ đầu tiên của động cơ đại diện cho trạng thái ban đầu hoàn toàn lành mạnh.",
            "Các tham số trung bình và độ lệch chuẩn được tính toán duy nhất trên dữ liệu lành mạnh (RUL > 125).",
            "Khi suy thoái xuất hiện, các giá trị chuẩn hóa bị kéo dạt về vùng đuôi xác suất thấp, tạo cơ sở toán học để phát hiện."
        ], Inches(8.8), Inches(1.6), Inches(3.7), Inches(5.3))
    ]
    for title, pts, l, t, w, h in cards_s6:
        create_card(s6, l, t, w, h)
        tb = s6.shapes.add_textbox(l + Inches(0.2), t + Inches(0.2), w - Inches(0.4), h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        format_paragraph(tf.paragraphs[0], title, size=14, bold=True, color=NAVY_DARK, space_after=8)
        for pt in pts:
            p = tf.add_paragraph()
            format_paragraph(p, f"• {pt}", size=11, space_after=6)

    # Slide 7: Tại sao áp dụng GMM?
    s7 = prs.slides.add_slide(blank_layout)
    add_slide_header(s7, "Tại Sao Áp Dụng Mô Hình Hỗn Hợp Gaussian (GMM)?", "Mô Hình Toán Học")

    create_card(s7, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b7_l = s7.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf7_l = b7_l.text_frame
    tf7_l.word_wrap = True
    format_paragraph(tf7_l.paragraphs[0], "Bản Chất Đa Phương Thái Của Vận Hành Bay", size=15, bold=True, color=NAVY_DARK, space_after=8)

    gmm_reasons_vn = [
        ("Đa chế độ bay:", " Động cơ không hoạt động quanh một điểm cố định mà di chuyển qua 6 chế độ vận hành (tổ hợp độ cao, tốc độ, góc mở bướm ga)."),
        ("Sự thất bại của Gaussian đơn:", " Một hàm Gaussian đơn N(mu, Sigma) giả định dữ liệu có dạng elip đơn đỉnh. Khi áp dụng cho 6 cụm chế độ bay, nó sẽ bao trùm cả các khoảng không gian trống, làm phương sai bị thổi phồng quá mức."),
        ("Hậu quả làm mờ bất thường:", " Phương sai bị thổi phồng sẽ khiến các điểm suy thoái của chế độ này lại vô tình rơi vào vùng xác suất cao của chế độ khác, làm mất độ nhạy phát hiện."),
        ("Tổ hợp tuyến tính k thành phần:", " Mô hình GMM sử dụng k=6 thành phần Gaussian, mỗi thành phần mô tả chính xác một chế độ bay cụ thể.")
    ]
    for h, txt in gmm_reasons_vn:
        p = tf7_l.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=12, space_after=7)

    create_card(s7, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b7_r = s7.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf7_r = b7_r.text_frame
    tf7_r.word_wrap = True
    format_paragraph(tf7_r.paragraphs[0], "Công Thức Toán Học & Điểm Bất Thường", size=15, bold=True, color=NAVY_DARK, space_after=8)

    gmm_math_vn = [
        ("Hàm mật độ hỗn hợp GMM:", " Với một véc-tơ quan sát x in R^d:"),
        ("  p(x; phi, mu, Sigma) = SUM_{j=1}^k phi_j * N(x; mu_j, Sigma_j)", ""),
        ("Ràng buộc tham số:", " phi_j >= 0, SUM_{j=1}^k phi_j = 1; mu_j in R^d; Sigma_j in R^{d x d} (ma trận đối xứng xác định dương)."),
        ("Thành phần Gaussian đa biến:", " N(x; mu_j, Sigma_j) = (2*pi)^{-d/2} * |Sigma_j|^{-1/2} * exp(-0.5 * (x - mu_j)^T * Sigma_j^{-1} * (x - mu_j))"),
        ("Điểm số bất thường Negative Log-Likelihood:", " Score(x) = -log p(x) = -log( SUM_{j=1}^k phi_j * N(x; mu_j, Sigma_j) )"),
        ("Nguyên tắc cảnh báo:", " Cảnh báo bất thường được kích hoạt khi Score(x) > tau (với tau là ngưỡng dung sai được hiệu chuẩn).")
    ]
    for h, txt in gmm_math_vn:
        p = tf7_r.add_paragraph()
        is_f = "SUM" in h or "Score(x)" in h or "Cảnh báo" in h
        format_paragraph(p, f"{h}{txt}", size=11.5, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=5)

    # Slide 8: Thuật toán EM: Cơ sở lý thuyết & Bất đẳng thức Jensen (CS229)
    s8 = prs.slides.add_slide(blank_layout)
    add_slide_header(s8, "Thuật Toán EM: Cơ Sở Biến Ẩn & Bất Đẳng Thức Jensen", "Bài Giảng CS229")

    create_card(s8, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b8_l = s8.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf8_l = b8_l.text_frame
    tf8_l.word_wrap = True
    format_paragraph(tf8_l.paragraphs[0], "Vấn Đề Biến Ẩn & Hàm Hợp Lý Không Đầy Đủ", size=15, bold=True, color=NAVY_DARK, space_after=8)

    em_latent_vn = [
        ("Biến ẩn z không quan sát được:", " Với mỗi chu kỳ bay x^(i), ta không biết nó được sinh ra từ thành phần Gaussian z^(i) in {1, ..., k} nào."),
        ("Hàm log-likelihood của dữ liệu:", " ell(theta) = SUM_{i=1}^m log p(x^(i); theta) = SUM_{i=1}^m log SUM_{z=1}^k p(x^(i), z; theta)"),
        ("Tại sao không thể giải đóng (MLE):", " Dấu tổng nằm bên trong hàm logarit. Khi lấy đạo hàm d/d_theta ell = 0, các tham số giữa các thành phần bị vướng vào nhau, không thể rút ra nghiệm giải tích dạng đóng."),
        ("Phương pháp chặn dưới (Lower Bound):", " Thay vì tối ưu trực tiếp ell(theta), thuật toán EM xây dựng một chặn dưới và liên tục nâng cao chặn dưới này qua từng bước lặp.")
    ]
    for h, txt in em_latent_vn:
        p = tf8_l.add_paragraph()
        is_f = "ell(theta)" in h
        format_paragraph(p, f"• {h}{txt}", size=12, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=7)

    create_card(s8, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b8_r = s8.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf8_r = b8_r.text_frame
    tf8_r.word_wrap = True
    format_paragraph(tf8_r.paragraphs[0], "Bất Đẳng Thức Jensen & Chặn Dưới J(Q, theta)", size=15, bold=True, color=NAVY_DARK, space_after=8)

    em_jensen_vn = [
        ("Bất đẳng thức Jensen:", " Với hàm lõm f(x) = log(x), ta có: E[log(X)] <= log(E[X])."),
        ("Phân bố tùy ý Q_i trên biến ẩn:", " Gọi Q_i(z) là một phân bố xác suất bất kỳ trên z (SUM_z Q_i(z) = 1, Q_i(z) >= 0)."),
        ("Biến đổi hàm log-likelihood:", " ell(theta) = SUM_i log SUM_z Q_i(z) * [ p(x^(i), z; theta) / Q_i(z) ]"),
        ("Áp dụng Jensen thu được chặn dưới J:", " ell(theta) >= SUM_i SUM_z Q_i(z) * log [ p(x^(i), z; theta) / Q_i(z) ] = J(Q, theta)"),
        ("Bản chất thuật toán EM:", " EM thực chất là thuật toán leo đồi theo tọa độ (coordinate ascent) trên hàm mục tiêu J(Q, theta): Bước E cực đại theo Q, Bước M cực đại theo theta.")
    ]
    for h, txt in em_jensen_vn:
        p = tf8_r.add_paragraph()
        is_f = "ell(theta) >=" in h or "Jensen" in h
        format_paragraph(p, f"• {h}{txt}", size=11.5, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=6)

    # Slide 9: Thuật toán EM: Bước E, Bước M & Chứng minh hội tụ (CS229)
    s9 = prs.slides.add_slide(blank_layout)
    add_slide_header(s9, "Thuật Toán EM: Bước Lặp & Chứng Minh Hội Tụ", "Bài Giảng CS229")

    create_card(s9, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b9_l = s9.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf9_l = b9_l.text_frame
    tf9_l.word_wrap = True
    format_paragraph(tf9_l.paragraphs[0], "Chi Tiết Hai Bước Lặp Của EM", size=15, bold=True, color=NAVY_DARK, space_after=8)

    em_steps_vn = [
        ("1. Bước E (Expectation - Kỳ vọng):", " Để chặn dưới J(Q, theta) tiếp xúc chặt chẽ với ell(theta), Jensen phải đạt dấu đẳng thức. Điều này xảy ra khi Q_i(z) chính là xác suất hậu nghiệm:"),
        ("  w_j^(i) = p(z^(i) = j | x^(i); theta)", ""),
        ("Công thức tính trọng số mềm w_j^(i):", " w_j^(i) = [ phi_j * N(x^(i); mu_j, Sigma_j) ] / [ SUM_{l=1}^k phi_l * N(x^(i); mu_l, Sigma_l) ]"),
        ("2. Bước M (Maximization - Cực đại hóa):", " Cố định w_j^(i), cực đại hóa J(Q, theta) theo từng tham số, thu được nghiệm đóng dạng giải tích:"),
        ("  phi_j = (1/m) * SUM_{i=1}^m w_j^(i)", ""),
        ("  mu_j = [ SUM_{i=1}^m w_j^(i) * x^(i) ] / [ SUM_{i=1}^m w_j^(i) ]", ""),
        ("  Sigma_j = [ SUM_{i=1}^m w_j^(i) * (x^(i) - mu_j)(x^(i) - mu_j)^T ] / [ SUM_{i=1}^m w_j^(i) ] + lambda * I", ""),
        ("Điều chuẩn hiệp phương sai (lambda):", " Thêm lambda = 1e-3 vào đường chéo để ma trận luôn xác định dương và ổn định số học.")
    ]
    for h, txt in em_steps_vn:
        p = tf9_l.add_paragraph()
        is_f = "w_j^(i) =" in h or "phi_j =" in h or "mu_j =" in h or "Sigma_j =" in h
        format_paragraph(p, f"{h}{txt}", size=11, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=4)

    create_card(s9, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b9_r = s9.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf9_r = b9_r.text_frame
    tf9_r.word_wrap = True
    format_paragraph(tf9_r.paragraphs[0], "Chứng Minh Tính Hội Tụ Đơn Điệu", size=15, bold=True, color=NAVY_DARK, space_after=8)

    em_proof_vn = [
        ("Hai lần lặp liên tiếp:", " Gọi theta^(t) và theta^(t+1) là tham số mô hình tại 2 bước lặp liên tiếp của thuật toán EM."),
        ("Dấu đẳng thức tại theta^(t):", " Tại bước E, việc chọn Q_i bằng xác suất hậu nghiệm bảo đảm dấu bằng trong bất đẳng thức Jensen xảy ra:"),
        ("  ell(theta^(t)) = J( Q^(t), theta^(t) )", ""),
        ("Cực đại hóa tại bước M:", " theta^(t+1) được chọn chính là nghiệm cực đại hóa của hàm J theo theta:"),
        ("  J( Q^(t), theta^(t+1) ) >= J( Q^(t), theta^(t) )", ""),
        ("Tính chất chặn dưới:", " Do J luôn là chặn dưới của ell với mọi theta: ell(theta^(t+1)) >= J( Q^(t), theta^(t+1) )."),
        ("Chuỗi bất đẳng thức đơn điệu:", " ell(theta^(t+1)) >= J( Q^(t), theta^(t+1) ) >= J( Q^(t), theta^(t) ) = ell(theta^(t))"),
        ("Kết luận lý thuyết:", " Hàm hợp lý ell(theta) luôn tăng đơn điệu sau mỗi vòng lặp, bảo đảm thuật toán hội tụ ổn định mà không bị phân kỳ.")
    ]
    for h, txt in em_proof_vn:
        p = tf9_r.add_paragraph()
        is_f = "ell(theta^(t+1)) >=" in h or "J(" in h
        format_paragraph(p, f"• {h}{txt}", size=11.5, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=5)

    # Slide 10: Kỳ vọng về kết quả của mô hình (Expected Results)
    s10 = prs.slides.add_slide(blank_layout)
    add_slide_header(s10, "Kỳ Vọng Về Kết Quả Của Mô Hình GMM-EM", "Kỳ Vọng Kỹ Thuật")

    exp_cards_cmapss = [
        ("1. Tách Biệt Phân Bố Mật Độ Hai Trạng Thái", 
         "Kỳ vọng các chu kỳ bay lành mạnh (RUL > 125) sẽ tập trung ở vùng mật độ xác suất cao (log-likelihood lớn). Khi suy thoái cơ khí xuất hiện (RUL <= 125), các điểm quan sát sẽ trôi dạt ra vùng biên, tạo ra sự tách biệt phân bố rõ rệt.",
         Inches(0.8), Inches(1.6), Inches(5.7), Inches(2.5)),

        ("2. Suy Giảm Đơn Điệu Theo Vòng Đời Động Cơ", 
         "Kỳ vọng hàm mật độ xác suất theo thời gian sẽ duy trì ổn định trong giai đoạn đầu đời của động cơ, sau đó bắt đầu suy giảm liên tục khi hư hỏng tích lũy, cung cấp một chỉ số sức khỏe liên tục phản ánh độ hao mòn cơ khí.",
         Inches(6.8), Inches(1.6), Inches(5.7), Inches(2.5)),

        ("3. Cung Cấp Cảnh Báo Sớm Hàng Chục Chu Kỳ", 
         "Mô hình được kỳ vọng sẽ kích hoạt cảnh báo bất thường liên tục trước khi động cơ hỏng hóc hoàn toàn hàng chục chu kỳ bay, giúp kỹ sư bảo dưỡng có đủ thời gian chuẩn bị linh kiện và xếp lịch kiểm tra tại xưởng.",
         Inches(0.8), Inches(4.4), Inches(5.7), Inches(2.5)),

        ("4. Ưu Tiên Độ Nhạy (Recall) Trong Vận Hành", 
         "Trong an toàn hàng không, việc bỏ sót động cơ suy thoái (False Negative) có hậu quả đặc biệt nghiêm trọng. Do đó, việc hiệu chuẩn ngưỡng quyết định tau kỳ vọng tối ưu hóa độ nhạy cao để bảo đảm bắt trọn các chu kỳ nguy hiểm.",
         Inches(6.8), Inches(4.4), Inches(5.7), Inches(2.5))
    ]
    for title, desc, l, t, w, h in exp_cards_cmapss:
        create_card(s10, l, t, w, h)
        tb = s10.shapes.add_textbox(l + Inches(0.2), t + Inches(0.15), w - Inches(0.4), h - Inches(0.3))
        tf = tb.text_frame
        tf.word_wrap = True
        format_paragraph(tf.paragraphs[0], title, size=14, bold=True, color=NAVY_DARK, space_after=6)
        p = tf.add_paragraph()
        format_paragraph(p, desc, size=11.5, space_after=4)

    # Slide 11: Tóm tắt & Kết luận kỹ thuật
    s11 = prs.slides.add_slide(blank_layout)
    add_slide_header(s11, "Tóm Tắt & Kết Luận Kỹ Thuật (C-MAPSS)", "Kết Luận")

    sum_cards_c = [
        ("Tính Khả Thi Của Học Không Giám Sát", [
            "Mô hình GMM huấn luyện bằng EM trên dữ liệu lành mạnh hoàn toàn có khả năng phát hiện suy thoái mà không đòi hỏi nhãn sự cố trong tập huấn luyện.",
            "Chuẩn hóa Zero-Leakage dựa trên các chu kỳ lành mạnh ban đầu giữ vai trò quyết định giúp bộc lộ rõ nét sự lệch pha của động cơ khi hư hỏng.",
            "Điểm số Negative Log-Likelihood cung cấp một thước đo suy thoái khách quan, có căn cứ xác suất thống kê vững chắc."
        ], Inches(0.8), Inches(1.6), Inches(3.7), Inches(5.3)),

        ("Nền Tảng Toán Học Chặt Chẽ", [
            "Lý thuyết từ bài giảng CS229 giải quyết trọn vẹn bài toán ước lượng tham số khi có biến ẩn z đại diện cho chế độ vận hành.",
            "Bất đẳng thức Jensen cung cấp chặn dưới tối ưu J(Q, theta), biến bài toán tối ưu phi tuyến phức tạp thành các bước lặp đóng giản dị.",
            "Chứng minh hội tụ đơn điệu bảo đảm quá trình huấn luyện diễn ra ổn định, không gặp rủi ro phân kỳ số học."
        ], Inches(4.8), Inches(1.6), Inches(3.7), Inches(5.3)),

        ("Ý Nghĩa Ứng Dụng Thực Tiễn", [
            "Dữ liệu ảnh chụp cruise của C-MAPSS chứng minh rằng ngay cả các phép đo cân bằng tĩnh cũng chứa đựng thông tin suy thoái quý giá.",
            "Mô hình cho phép chuyển đổi từ phương thức bảo dưỡng định kỳ thụ động sang bảo dưỡng dự đoán theo tình trạng thực tế (CBM).",
            "Mở đường cho việc mở rộng sang các bộ dữ liệu thời gian thực có tần số lấy mẫu cao hơn như N-CMAPSS."
        ], Inches(8.8), Inches(1.6), Inches(3.7), Inches(5.3))
    ]
    for title, pts, l, t, w, h in sum_cards_c:
        create_card(s11, l, t, w, h)
        tb = s11.shapes.add_textbox(l + Inches(0.2), t + Inches(0.2), w - Inches(0.4), h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        format_paragraph(tf.paragraphs[0], title, size=14, bold=True, color=NAVY_DARK, space_after=8)
        for pt in pts:
            p = tf.add_paragraph()
            format_paragraph(p, f"• {pt}", size=11, space_after=6)

    enforce_times_new_roman(prs)
    filename = "C_MAPSS_Phat_Hien_Bat_Thuong_Dong_Co.pptx"
    prs.save(filename)
    print(f"Đã lưu thành công bài thuyết trình C-MAPSS: {filename}")


# =============================================================================
# PRESENTATION 2: NASA N-CMAPSS (Folder 17)
# =============================================================================
def build_ncmapss_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Slide 1: Trang tiêu đề
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY_DARK
    bg1.line.color.rgb = NAVY_DARK

    t_box = s1.shapes.add_textbox(Inches(1.2), Inches(1.8), Inches(11.0), Inches(3.4))
    tf1 = t_box.text_frame
    tf1.word_wrap = True

    p0 = tf1.paragraphs[0]
    format_paragraph(p0, "PHÁT HIỆN BẤT THƯỜNG TRÊN ĐỘNG CƠ MÁY BAY", size=34, bold=True, color=WHITE, space_after=14)

    p1 = tf1.add_paragraph()
    format_paragraph(p1, "Học Không Giám Sát Với Mô Hình Hỗn Hợp Gaussian (GMM) và Thuật Toán EM", 
                     size=19, color=RGBColor(210, 225, 245), space_after=20)

    p2 = tf1.add_paragraph()
    format_paragraph(p2, "Phân Tích Chuyên Sâu Bộ Dữ Liệu Thế Hệ Mới NASA N-CMAPSS (Folder 17)", 
                     size=15, italic=True, color=RGBColor(175, 195, 220), space_after=28)

    sub_box = s1.shapes.add_textbox(Inches(1.2), Inches(5.4), Inches(11.0), Inches(1.2))
    tf_sub = sub_box.text_frame
    ps1 = tf_sub.paragraphs[0]
    format_paragraph(ps1, "Chuỗi Thời Gian 1 Hz  •  Động Học Quá Độ  •  Thuật Toán EM (CS229)  •  Kỳ Vọng Mô Hình", 
                     size=13, bold=True, color=RGBColor(220, 230, 245), space_after=6)
    ps2 = tf_sub.add_paragraph()
    format_paragraph(ps2, "Phông chữ: Times New Roman  |  Trình bày giản dị, súc tích, không ngôn từ hoa mỹ", 
                     size=11, italic=True, color=RGBColor(160, 180, 205))

    # Slide 2: Tổng quan & Nhu cầu dữ liệu quá độ độ phân giải cao
    s2 = prs.slides.add_slide(blank_layout)
    add_slide_header(s2, "Tổng Quan: Nhu Cầu Về Dữ Liệu Quá Độ Chuyến Bay", "Đặt Vấn Đề")

    create_card(s2, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b2_l = s2.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf2_l = b2_l.text_frame
    tf2_l.word_wrap = True
    format_paragraph(tf2_l.paragraphs[0], "Hạn Chế Của Dữ Liệu Ảnh Chụp Tĩnh", size=15, bold=True, color=NAVY_DARK, space_after=10)

    bullets_2l = [
        ("Thiếu sót quá trình động học:", " Dữ liệu ảnh chụp tĩnh chỉ ghi nhận một điểm cân bằng ở chế độ hành trình (cruise), hoàn toàn bỏ qua các pha leo cao (climb) và hạ cánh (descent) – nơi động cơ chịu tải trọng nhiệt động học lớn nhất."),
        ("Không phản ánh lịch sử tải trọng:", " Sự tích lũy hư hỏng trong thực tế phụ thuộc trực tiếp vào lịch sử vận hành và cường độ biến thiên công suất trong suốt chuyến bay."),
        ("Nhu cầu dữ liệu thế hệ mới:", " N-CMAPSS được phát triển để khắc phục các hạn chế này, cung cấp chuỗi thời gian liên tục mô phỏng các chuyến bay thương mại tiêu chuẩn."),
        ("Mục tiêu bài toán:", " Xây dựng mô hình học không giám sát có khả năng theo dõi liên tục tình trạng động cơ qua các pha bay biến thiên liên tục.")
    ]
    for h, txt in bullets_2l:
        p = tf2_l.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=12, space_after=7)

    create_card(s2, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b2_r = s2.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf2_r = b2_r.text_frame
    tf2_r.word_wrap = True
    format_paragraph(tf2_r.paragraphs[0], "Giải Pháp Ước Lượng Mật Độ Đa Biến", size=15, bold=True, color=NAVY_DARK, space_after=10)

    bullets_2r = [
        ("Không gian kết hợp (W + Xs):", " Mô hình hóa đồng thời cả điều kiện môi trường bên ngoài (W) và phản ứng của các cảm biến nhiệt động lực học bên trong (Xs)."),
        ("Mô hình GMM đa thành phần:", " Sử dụng GMM để nắm bắt các chế độ bay khác nhau trong một chuyến bay thương mại hoàn chỉnh."),
        ("Thuật toán EM chuẩn mực:", " Ước lượng tham số tự động dựa trên biến ẩn z mà không cần dán nhãn thủ công từng pha bay."),
        ("Theo dõi sức khỏe theo thời gian thực:", " Tính toán điểm số bất thường Negative Log-Likelihood tại từng giây dữ liệu, cho phép phát hiện tức thời khi động cơ chớm suy thoái.")
    ]
    for h, txt in bullets_2r:
        p = tf2_r.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=12, space_after=7)

    # Slide 3: Khung điều kiện bay thực tế & Kiến trúc động cơ
    s3 = prs.slides.add_slide(blank_layout)
    add_slide_header(s3, "Khung Điều Kiện Bay Thực Tế & Kiến Trúc Động Cơ", "Khung Vận Hành")

    create_card(s3, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    add_fitted_image(s3, "presentation_assets/cmapss_engine_schematic.png",
                     Inches(0.9), Inches(1.8), Inches(5.5), Inches(2.2),
                     caption="Hình 1: Sơ đồ động cơ turbofan và các trạm đo cảm biến khí đường dẫn (Arias Chao et al., 2020).")
    add_fitted_image(s3, "presentation_assets/flight_envelope.png",
                     Inches(0.9), Inches(4.3), Inches(5.5), Inches(2.2),
                     caption="Hình 2: Khung điều kiện bay thương mại thực tế: Độ cao (0 - 40.000 ft) và Số Mach (0 - 0.90).")

    create_card(s3, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b3 = s3.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf3 = b3.text_frame
    tf3.word_wrap = True
    format_paragraph(tf3.paragraphs[0], "Tương Quan Giữa Môi Trường & Động Cơ", size=15, bold=True, color=NAVY_DARK, space_after=8)

    env_points = [
        ("Mô hình khí quyển chân thực:", " Động cơ vận hành trên toàn bộ dải độ cao từ mực nước biển đến 40.000 ft, số Mach từ 0 đến 0.90 và nhiệt độ môi trường từ -60 đến 103 độ F."),
        ("Hệ thống quản lý công suất (Power-Management):", " Điều chỉnh lực đẩy linh hoạt theo các giai đoạn bay, tạo ra sự biến thiên liên tục của lưu lượng khí và công nén."),
        ("Tải trọng nhiệt động học biến đổi:", " Áp suất và nhiệt độ tại các trạm đo thay đổi theo cả tác động của môi trường ngoài (W) lẫn chế độ ga của phi công (TRA)."),
        ("Tách biệt nguyên nhân biến động:", " Mô hình cần học được phân bố liên hợp giữa W và cảm biến Xs để không nhầm lẫn giữa việc 'thay đổi độ cao' với 'hư hỏng động cơ'.")
    ]
    for h, txt in env_points:
        p = tf3.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=11.5, space_after=6)

    # Slide 4: Tóm tắt bộ dữ liệu NASA N-CMAPSS (Folder 17)
    s4 = prs.slides.add_slide(blank_layout)
    add_slide_header(s4, "Tóm Tắt Bộ Dữ Liệu: NASA N-CMAPSS (Folder 17)", "Dữ Liệu")

    create_card(s4, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b4_l = s4.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf4_l = b4_l.text_frame
    tf4_l.word_wrap = True
    format_paragraph(tf4_l.paragraphs[0], "Đặc Tính Dữ Liệu Quá Độ & Đội Bay", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_specs_vn = [
        ("Nguồn gốc:", " Bộ dữ liệu N-CMAPSS (Arias Chao et al., 2020) do ETH Zurich và NASA Ames Research Center công bố."),
        ("Tần số lấy mẫu cao:", " Chuỗi thời gian liên tục 1 Hz ghi nhận chi tiết toàn bộ chu trình: lăn bánh trên đường lăn, cất cánh, leo cao, các giai đoạn bay bằng ở các mực bay khác nhau, hạ cánh và tiếp đất."),
        ("3 Phân hạng chuyến bay:", " Mô phỏng các chặng bay thương mại châu Âu thực tế: Chặng ngắn (Class 1), Chặng trung bình (Class 2), Chặng dài (Class 3)."),
        ("Quy mô đội bay (9 động cơ):", " Tổng cộng hơn 6,5 triệu chu kỳ giây vận hành:"),
        ("  • Đội phát triển (Units 2, 5, 10, 16, 18, 20):", " 5.263.447 chu kỳ giây dùng để huấn luyện và hiệu chuẩn."),
        ("  • Đội kiểm thử độc lập (Units 11, 14, 15):", " 1.253.743 chu kỳ giây đánh giá hoàn toàn khách quan.")
    ]
    for h, txt in nc_specs_vn:
        p = tf4_l.add_paragraph()
        format_paragraph(p, f"{h}{txt}", size=11.5, space_after=5)

    create_card(s4, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b4_r = s4.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf4_r = b4_r.text_frame
    tf4_r.word_wrap = True
    format_paragraph(tf4_r.paragraphs[0], "18 Kênh Đặc Trưng & Nhãn Trạng Thái Vật Lý", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_feats_vn = [
        ("4 Thông số điều kiện bay (W):", " Độ cao (alt), Số Mach, Góc tay ga (TRA), Nhiệt độ tổng đầu vào (T2)."),
        ("14 Cảm biến vật lý (Xs):", " Lưu lượng nhiên liệu (Wf), Tốc độ vòng quay trục (Nf, Nc), Nhiệt độ khí đường dẫn (T24, T30, T48, T50), Áp suất tĩnh và tổng (P15, P2, P21, P24, Ps30, P40, P50)."),
        ("Nhãn trạng thái vật lý thực tế (hs):", " Khác với C-MAPSS dùng ngưỡng RUL nhân tạo, N-CMAPSS cung cấp nhãn chuyển tiếp trạng thái vật lý chuẩn xác:"),
        ("  • Trạng thái bình thường (hs = 1.0):", " Giai đoạn động cơ vận hành hoàn toàn lành mạnh (chu kỳ t < ts)."),
        ("  • Trạng thái suy thoái (hs = 0.0):", " Quá trình suy thoái cơ khí bắt đầu xuất hiện tại chu kỳ ts và lan truyền đến khi hỏng hóc hoàn toàn.")
    ]
    for h, txt in nc_feats_vn:
        p = tf4_r.add_paragraph()
        format_paragraph(p, f"{h}{txt}", size=11.5, space_after=5)

    # Slide 5: Dấu vết chuyến bay 1 Hz & Phân tích PCA
    s5 = prs.slides.add_slide(blank_layout)
    add_slide_header(s5, "Tín Hiệu Quá Độ 1 Hz & Phân Tích Đặc Trưng PCA", "Khám Phá Dữ Liệu")

    create_card(s5, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    add_fitted_image(s5, "presentation_assets/flight_traces.png",
                     Inches(0.9), Inches(1.8), Inches(5.5), Inches(2.3),
                     caption="Hình 3: Chuỗi thời gian 1 Hz của một chuyến bay: Độ cao, Số Mach, Góc ga TRA, Nhiệt độ T2.")
    add_fitted_image(s5, "Work on 17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2/Output/pca_feature_analysis.png",
                     Inches(0.9), Inches(4.3), Inches(5.5), Inches(2.3),
                     caption="Hình 4: Phân tích PCA 6 bảng cho N-CMAPSS: Giữ lại 98.39% phương sai trong 2 thành phần chính.")

    create_card(s5, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b5 = s5.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf5 = b5.text_frame
    tf5.word_wrap = True
    format_paragraph(tf5.paragraphs[0], "Đặc Tính Hình Học Của Dữ Liệu Quá Độ", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_pca_insights = [
        ("Nén phương sai vượt trội:", " Biểu đồ Scree chứng minh PC1 giải thích 68.35% và PC2 giải thích 30.04%. Chỉ với 2 thành phần chính, mô hình nắm bắt tới 98.39% tổng phương sai của chuỗi thời gian quá độ phức tạp."),
        ("Tách biệt giữa đầu vào và phản hồi:", " Phân tích Biplot cho thấy: Tốc độ quay trục (Nf, Nc) và góc ga (TRA) định hướng theo PC2; trong khi áp suất khí đường dẫn (P40, Ps30, P24) và lưu lượng nhiên liệu (Wf) định hướng dọc theo PC1."),
        ("Đa tạp chuyến bay thương mại:", " Dữ liệu hình thành các đường cong đa tạp mượt mà tương ứng với 3 phân hạng bay (Class 1, 2, 3) mà không bị phân tán hỗn loạn."),
        ("Độ trôi khi suy thoái xuất hiện:", " Khi động cơ bước vào pha suy thoái (hs = 0.0), quỹ đạo trạng thái lập tức tách rời khỏi đa tạp lành mạnh chuẩn mực.")
    ]
    for h, txt in nc_pca_insights:
        p = tf5.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=11.5, space_after=6)

    # Slide 6: Tại sao dữ liệu N-CMAPSS dùng để phát hiện bất thường?
    s6 = prs.slides.add_slide(blank_layout)
    add_slide_header(s6, "Cơ Sở Nhiệt Động Học Để Phát Hiện Bất Thường", "Cơ Sở Vật Lý")

    cards_s6_nc = [
        ("1. Động Học Suy Thoái Phụ Thuộc Lịch Sử", [
            "Hư hỏng linh kiện (mòn cánh nén HPC, xói mòn tuabin HPT) tích lũy theo cường độ và số giờ bay thực tế.",
            "Suy thoái làm suy giảm hiệu suất và lưu lượng dòng khí của cụm tuabin - máy nén.",
            "Tần số 1 Hz ghi nhận chính xác thời điểm tổn thất cơ khí bắt đầu vượt qua dung sai chế tạo ban đầu."
        ], Inches(0.8), Inches(1.6), Inches(3.7), Inches(5.3)),

        ("2. Phản Ứng Động Của Hệ Thống Điều Khiển", [
            "Hệ thống FADEC liên tục điều biến lưu lượng nhiên liệu (Wf) để đáp ứng lực đẩy yêu cầu ở từng giây bay.",
            "Để đạt cùng một lực đẩy tại cùng độ cao và Mach, động cơ suy thoái phải tiêu hao nhiều nhiên liệu hơn và nhiệt độ T50 cao hơn.",
            "Mối tương quan động giữa lệnh điều khiển (W) và phản hồi cảm biến (Xs) tạo nên tín hiệu phát hiện bất thường cực kỳ rõ nét."
        ], Inches(4.8), Inches(1.6), Inches(3.7), Inches(5.3)),

        ("3. Chuẩn Hóa Zero-Leakage Chuẩn Xác", [
            "Được thiết lập dựa trên nhãn trạng thái vật lý thực tế hs = 1.0 (trước chu kỳ chuyển tiếp ts).",
            "Toàn bộ tham số trung bình và phương sai được tính trên các chuyến bay lành mạnh nguyên bản.",
            "Khi động cơ bước qua thời điểm ts, các đặc trưng nhanh chóng lệch khỏi phân bố chuẩn, tạo độ tương phản mạnh."
        ], Inches(8.8), Inches(1.6), Inches(3.7), Inches(5.3))
    ]
    for title, pts, l, t, w, h in cards_s6_nc:
        create_card(s6, l, t, w, h)
        tb = s6.shapes.add_textbox(l + Inches(0.2), t + Inches(0.2), w - Inches(0.4), h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        format_paragraph(tf.paragraphs[0], title, size=14, bold=True, color=NAVY_DARK, space_after=8)
        for pt in pts:
            p = tf.add_paragraph()
            format_paragraph(p, f"• {pt}", size=11, space_after=6)

    # Slide 7: Tại sao áp dụng GMM?
    s7 = prs.slides.add_slide(blank_layout)
    add_slide_header(s7, "Tại Sao Áp Dụng Mô Hình Hỗn Hợp Gaussian (GMM)?", "Mô Hình Toán Học")

    create_card(s7, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b7_l = s7.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf7_l = b7_l.text_frame
    tf7_l.word_wrap = True
    format_paragraph(tf7_l.paragraphs[0], "Đa Chế Độ Bay Thương Mại Thực Tế", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_gmm_reasons = [
        ("Nhiều pha bay liên tục:", " Dữ liệu 1 Hz trải dài qua các pha bay rất khác nhau về lực đẩy và môi trường (lăn bánh, cất cánh toàn tải, leo cao, bay hành trình, lượn tiếp cận)."),
        ("Phân bố phi tuyến tính phức tạp:", " Không một hàm phân bố đơn lẻ nào có thể bao quát được không gian trạng thái từ mặt đất lên tới 40.000 ft."),
        ("Lợi thế của GMM:", " GMM mô hình hóa không gian lành mạnh thành tổ hợp k=6 phân bố Gaussian cục bộ, tương ứng với các pha và chế độ bay chủ đạo."),
        ("Bảo toàn độ nhạy phát hiện:", " Bằng cách bao bọc sát sao từng cụm trạng thái lành mạnh, mô hình phát hiện ngay lập tức bất kỳ sự dịch chuyển bất thường nào ra khỏi đường biên cục bộ.")
    ]
    for h, txt in nc_gmm_reasons:
        p = tf7_l.add_paragraph()
        format_paragraph(p, f"• {h}{txt}", size=12, space_after=7)

    create_card(s7, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b7_r = s7.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf7_r = b7_r.text_frame
    tf7_r.word_wrap = True
    format_paragraph(tf7_r.paragraphs[0], "Công Thức Toán Học & Điểm Bất Thường", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_gmm_math = [
        ("Hàm mật độ hỗn hợp GMM:", " Với véc-tơ 18 chiều x in R^18 (4 điều kiện W + 14 cảm biến Xs):"),
        ("  p(x; phi, mu, Sigma) = SUM_{j=1}^k phi_j * N(x; mu_j, Sigma_j)", ""),
        ("Ràng buộc trọng số:", " phi_j >= 0, SUM_{j=1}^k phi_j = 1."),
        ("Hàm mật độ thành phần:", " N(x; mu_j, Sigma_j) = (2*pi)^{-d/2} * |Sigma_j|^{-1/2} * exp(-0.5 * (x - mu_j)^T * Sigma_j^{-1} * (x - mu_j))"),
        ("Điểm số bất thường Negative Log-Likelihood:", " Score(x) = -log p(x) = -log( SUM_{j=1}^k phi_j * N(x; mu_j, Sigma_j) )"),
        ("Quyết định cảnh báo:", " Động cơ bị coi là bất thường tại thời điểm t nếu Score(x_t) > tau (tau là ngưỡng hiệu chuẩn).")
    ]
    for h, txt in nc_gmm_math:
        p = tf7_r.add_paragraph()
        is_f = "SUM" in h or "Score(x)" in h or "Quyết định" in h
        format_paragraph(p, f"{h}{txt}", size=11.5, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=5)

    # Slide 8: Thuật toán EM: Cơ sở lý thuyết & Bất đẳng thức Jensen (CS229)
    s8 = prs.slides.add_slide(blank_layout)
    add_slide_header(s8, "Thuật Toán EM: Cơ Sở Biến Ẩn & Bất Đẳng Thức Jensen", "Bài Giảng CS229")

    create_card(s8, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b8_l = s8.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf8_l = b8_l.text_frame
    tf8_l.word_wrap = True
    format_paragraph(tf8_l.paragraphs[0], "Bản Chất Bài Toán Biến Ẩn", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_em_latent = [
        ("Biến ẩn z trong chuỗi thời gian:", " Trong tập dữ liệu lớn hàng triệu điểm quan sát, ta không có thông tin dán nhãn giây nào thuộc thành phần phân bố z^(i) nào."),
        ("Hàm log-likelihood không đầy đủ:", " ell(theta) = SUM_{i=1}^m log p(x^(i); theta) = SUM_{i=1}^m log SUM_{z=1}^k p(x^(i), z; theta)"),
        ("Sự bế tắc của đạo hàm trực tiếp:", " Phép cộng nằm trong hàm logarit khiến việc giải phương trình vi phân d/d_theta ell = 0 trở nên bất khả thi."),
        ("Nhu cầu về thuật toán lặp:", " Thuật toán EM là công cụ toán học tối ưu để giải quyết bài toán ước lượng tham số khi có biến ẩn.")
    ]
    for h, txt in nc_em_latent:
        p = tf8_l.add_paragraph()
        is_f = "ell(theta)" in h
        format_paragraph(p, f"• {h}{txt}", size=12, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=7)

    create_card(s8, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b8_r = s8.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf8_r = b8_r.text_frame
    tf8_r.word_wrap = True
    format_paragraph(tf8_r.paragraphs[0], "Bất Đẳng Thức Jensen & Chặn Dưới J(Q, theta)", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_em_jensen = [
        ("Bất đẳng thức Jensen:", " Với hàm logarit là hàm lõm nghiêm ngặt, kỳ vọng của hàm logarit luôn nhỏ hơn hoặc bằng logarit của kỳ vọng: E[log(X)] <= log(E[X])."),
        ("Thiết lập phân bố trọng số Q_i:", " Đặt Q_i(z) là phân bố xác suất trên biến ẩn z thỏa mãn SUM_z Q_i(z) = 1."),
        ("Xây dựng chặn dưới:", " ell(theta) = SUM_i log SUM_z Q_i(z) * [ p(x^(i), z; theta) / Q_i(z) ]"),
        ("Chặn dưới J(Q, theta):", " ell(theta) >= SUM_i SUM_z Q_i(z) * log [ p(x^(i), z; theta) / Q_i(z) ] = J(Q, theta)"),
        ("Ý nghĩa thuật toán:", " Thay vì tối ưu hóa hàm ell phức tạp, ta luân phiên tối ưu hóa chặn dưới J(Q, theta) đơn giản hơn rất nhiều.")
    ]
    for h, txt in nc_em_jensen:
        p = tf8_r.add_paragraph()
        is_f = "ell(theta) >=" in h or "Jensen" in h
        format_paragraph(p, f"• {h}{txt}", size=11.5, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=6)

    # Slide 9: Thuật toán EM: Bước E, Bước M & Chứng minh hội tụ (CS229)
    s9 = prs.slides.add_slide(blank_layout)
    add_slide_header(s9, "Thuật Toán EM: Bước Lặp & Chứng Minh Hội Tụ", "Bài Giảng CS229")

    create_card(s9, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b9_l = s9.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf9_l = b9_l.text_frame
    tf9_l.word_wrap = True
    format_paragraph(tf9_l.paragraphs[0], "Các Bước Lặp Trong Thuật Toán EM", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_em_steps = [
        ("1. Bước E (Expectation - Kỳ vọng):", " Tính xác suất hậu nghiệm (trọng số mềm) của từng thành phần Gaussian đối với từng điểm dữ liệu:"),
        ("  w_j^(i) = p(z^(i) = j | x^(i); theta)", ""),
        ("Công thức trách nhiệm mềm w_j^(i):", " w_j^(i) = [ phi_j * N(x^(i); mu_j, Sigma_j) ] / [ SUM_{l=1}^k phi_l * N(x^(i); mu_l, Sigma_l) ]"),
        ("2. Bước M (Maximization - Cực đại hóa):", " Cập nhật trực tiếp các tham số mô hình dựa trên trọng số mềm thu được từ bước E:"),
        ("  phi_j = (1/m) * SUM_{i=1}^m w_j^(i)", ""),
        ("  mu_j = [ SUM_{i=1}^m w_j^(i) * x^(i) ] / [ SUM_{i=1}^m w_j^(i) ]", ""),
        ("  Sigma_j = [ SUM_{i=1}^m w_j^(i) * (x^(i) - mu_j)(x^(i) - mu_j)^T ] / [ SUM_{i=1}^m w_j^(i) ] + lambda * I", ""),
        ("Bảo đảm ổn định:", " Điều chuẩn đường chéo ma trận hiệp phương sai ngăn ngừa hiện tượng suy biến ma trận ở các chiều có phương sai nhỏ.")
    ]
    for h, txt in nc_em_steps:
        p = tf9_l.add_paragraph()
        is_f = "w_j^(i) =" in h or "phi_j =" in h or "mu_j =" in h or "Sigma_j =" in h
        format_paragraph(p, f"{h}{txt}", size=11, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=4)

    create_card(s9, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.3))
    b9_r = s9.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.3), Inches(4.9))
    tf9_r = b9_r.text_frame
    tf9_r.word_wrap = True
    format_paragraph(tf9_r.paragraphs[0], "Chứng Minh Tính Hội Tụ Đơn Điệu", size=15, bold=True, color=NAVY_DARK, space_after=8)

    nc_em_proof = [
        ("Ký hiệu hai bước lặp:", " Gọi theta^(t) và theta^(t+1) là hai trạng thái tham số liên tiếp."),
        ("Dấu bằng tại bước E:", " Lựa chọn Q_i^(t) chính bằng xác suất hậu nghiệm giúp Jensen đạt dấu đẳng thức tại theta^(t):"),
        ("  ell(theta^(t)) = J( Q^(t), theta^(t) )", ""),
        ("Cực đại hóa tại bước M:", " Tham số theta^(t+1) tối ưu hóa hàm J:"),
        ("  J( Q^(t), theta^(t+1) ) >= J( Q^(t), theta^(t) )", ""),
        ("Bản chất chặn dưới:", " ell(theta^(t+1)) >= J( Q^(t), theta^(t+1) ) theo định nghĩa bất đẳng thức."),
        ("Chuỗi hội tụ vững chắc:", " ell(theta^(t+1)) >= J( Q^(t), theta^(t+1) ) >= J( Q^(t), theta^(t) ) = ell(theta^(t))"),
        ("Bảo đảm toán học:", " Giá trị log-likelihood của toàn bộ dữ liệu luôn tăng đơn điệu qua từng chu kỳ EM, bảo đảm hội tụ an toàn.")
    ]
    for h, txt in nc_em_proof:
        p = tf9_r.add_paragraph()
        is_f = "ell(theta^(t+1)) >=" in h or "J(" in h
        format_paragraph(p, f"• {h}{txt}", size=11.5, bold=is_f, color=NAVY_DARK if is_f else BODY_TEXT, space_after=5)

    # Slide 10: Kỳ vọng về kết quả của mô hình (Expected Results)
    s10 = prs.slides.add_slide(blank_layout)
    add_slide_header(s10, "Kỳ Vọng Về Kết Quả Của Mô Hình GMM-EM", "Kỳ Vọng Kỹ Thuật")

    exp_cards_nc = [
        ("1. Tách Biệt Rõ Rệt Trạng Thái Lành Mạnh & Suy Thoái", 
         "Kỳ vọng dữ liệu chu kỳ lành mạnh (hs = 1.0) sẽ tập trung quanh vùng mật độ cao. Khi động cơ bước vào pha suy thoái (hs = 0.0), điểm log-likelihood kỳ vọng sẽ giảm sâu, tạo nên hai đỉnh phân bố bimodal hoàn toàn tách biệt.",
         Inches(0.8), Inches(1.6), Inches(5.7), Inches(2.5)),

        ("2. Đáp Ứng Nhanh Ngay Tại Thời Điểm Khởi Phát ts", 
         "Nhờ tần số lấy mẫu 1 Hz và nhãn chuyển tiếp trạng thái vật lý ts chính xác, mô hình được kỳ vọng sẽ lập tức phát hiện sự thay đổi và kích hoạt cảnh báo ngay tại những chu kỳ đầu tiên của quá trình suy thoái cơ khí.",
         Inches(6.8), Inches(1.6), Inches(5.7), Inches(2.5)),

        ("3. Thời Gian Cảnh Báo Sớm Ổn Định & Tin Cậy", 
         "Mô hình được kỳ vọng sẽ duy trì trạng thái cảnh báo liên tục trong suốt hàng chục chuyến bay trước khi động cơ xảy ra sự cố hỏng hóc hoàn toàn, cung cấp biên độ thời gian an toàn cho việc điều phối máy bay về trung tâm bảo dưỡng.",
         Inches(0.8), Inches(4.4), Inches(5.7), Inches(2.5)),

        ("4. Giảm Thiểu Cảnh Báo Giả Nhờ Không Gian Liên Hợp", 
         "Việc đưa 4 thông số điều kiện bay W vào không gian đặc trưng kỳ vọng sẽ loại bỏ triệt để các cảnh báo giả do máy bay thay đổi độ cao hoặc chế độ bay, bảo đảm chỉ có hư hỏng nhiệt động học thực sự mới kích hoạt báo động.",
         Inches(6.8), Inches(4.4), Inches(5.7), Inches(2.5))
    ]
    for title, desc, l, t, w, h in exp_cards_nc:
        create_card(s10, l, t, w, h)
        tb = s10.shapes.add_textbox(l + Inches(0.2), t + Inches(0.15), w - Inches(0.4), h - Inches(0.3))
        tf = tb.text_frame
        tf.word_wrap = True
        format_paragraph(tf.paragraphs[0], title, size=14, bold=True, color=NAVY_DARK, space_after=6)
        p = tf.add_paragraph()
        format_paragraph(p, desc, size=11.5, space_after=4)

    # Slide 11: Tóm tắt & Kết luận kỹ thuật
    s11 = prs.slides.add_slide(blank_layout)
    add_slide_header(s11, "Tóm Tắt & Kết Luận Kỹ Thuật (N-CMAPSS)", "Kết Luận")

    sum_cards_nc = [
        ("Bước Tiến Vượt Bậc Của N-CMAPSS", [
            "Chuỗi thời gian liên tục 1 Hz mô phỏng trọn vẹn các giai đoạn quá độ thực tế của chuyến bay thương mại, vượt trội so với ảnh chụp tĩnh cân bằng.",
            "Nhãn suy thoái vật lý hs chuẩn xác loại bỏ tính chủ quan của các ngưỡng RUL quy ước.",
            "Không gian kết hợp (W + Xs) phản ánh đầy đủ mối tương quan giữa điều khiển bay và phản hồi nhiệt động lực học."
        ], Inches(0.8), Inches(1.6), Inches(3.7), Inches(5.3)),

        ("Giá Trị Của Phương Pháp GMM-EM", [
            "Mô hình hoàn toàn không cần nhãn bất thường khi huấn luyện, hoàn toàn phù hợp với thực tiễn khai thác đội bay hàng không.",
            "Thuật toán EM với nền tảng bất đẳng thức Jensen bảo đảm tính tối ưu và hội tụ toán học chặt chẽ.",
            "Điểm số Negative Log-Likelihood cung cấp chỉ báo liên tục về mức độ suy thoái cơ khí theo thời gian thực."
        ], Inches(4.8), Inches(1.6), Inches(3.7), Inches(5.3)),

        ("Khả Năng Ứng Dụng Công Nghiệp", [
            "Mô hình có khả năng tích hợp trực tiếp vào hệ thống giám sát sức khỏe máy bay (Aircraft Health Monitoring Systems - AHMS).",
            "Cung cấp cảnh báo sớm tin cậy hàng chục chu kỳ bay, hỗ trợ quá trình chuyển dịch sang bảo dưỡng dự đoán thông minh.",
            "Giảm thiểu tối đa nguy cơ dừng bay đột xuất, tối ưu hóa chi phí vận hành cho các hãng hàng không thương mại."
        ], Inches(8.8), Inches(1.6), Inches(3.7), Inches(5.3))
    ]
    for title, pts, l, t, w, h in sum_cards_nc:
        create_card(s11, l, t, w, h)
        tb = s11.shapes.add_textbox(l + Inches(0.2), t + Inches(0.2), w - Inches(0.4), h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        format_paragraph(tf.paragraphs[0], title, size=14, bold=True, color=NAVY_DARK, space_after=8)
        for pt in pts:
            p = tf.add_paragraph()
            format_paragraph(p, f"• {pt}", size=11, space_after=6)

    enforce_times_new_roman(prs)
    filename = "N_CMAPSS_Phat_Hien_Bat_Thuong_Dong_Co.pptx"
    prs.save(filename)
    print(f"Đã lưu thành công bài thuyết trình N-CMAPSS: {filename}")


if __name__ == "__main__":
    build_cmapss_deck()
    build_ncmapss_deck()
