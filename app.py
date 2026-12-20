import io
import time
from datetime import datetime
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from gtts import gTTS
from ultralytics import YOLO

# 1. Cấu hình trang Web
st.set_page_config(
    page_title="VSL Converter - Nhận diện Ngôn ngữ Ký hiệu Tiếng Việt",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. CSS phong cách tối giản viền nét đứt (Tông xanh dương ICTU)
st.markdown(
    """
    <style>
        /* Nền trắng sáng nhẹ nhàng giống trang tool hiện đại */
        .stApp {
            background-color: #F8FAFC;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 3rem;
            max-width: 1120px;
        }

        /* Ẩn header mặc định rườm rà của Streamlit */
        header[data-testid="stHeader"] {
            background: transparent;
        }

        /* Navbar trên cùng */
        .top-navbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background-color: #FFFFFF;
            padding: 0.85rem 1.5rem;
            border-radius: 14px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 2px 10px rgba(11, 60, 116, 0.04);
            margin-bottom: 1.5rem;
        }
        .nav-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.15rem;
            font-weight: 800;
            color: #0B3C74;
        }
        .nav-icon-box {
            background-color: #1565C0;
            color: #FFFFFF;
            width: 34px;
            height: 34px;
            border-radius: 8px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1.1rem;
        }
        .nav-badge {
            background-color: #EFF6FF;
            color: #1565C0;
            border: 1px solid #BFDBFE;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
        }

        /* Khung viền nét đứt ở giữa (Hero Upload Box) */
        .hero-dashed-box {
            background-color: #FFFFFF;
            border: 2px dashed #93C5FD;
            border-radius: 20px;
            padding: 2.2rem 2rem 1.8rem 2rem;
            text-align: center;
            box-shadow: 0 8px 24px rgba(21, 101, 192, 0.05);
            margin-bottom: 1.5rem;
        }
        .hero-logo-title {
            display: inline-flex;
            align-items: center;
            gap: 12px;
            font-size: 1.85rem;
            font-weight: 800;
            color: #0B3C74;
            margin-bottom: 0.35rem;
        }
        .hero-logo-square {
            background: linear-gradient(135deg, #0B3C74, #1565C0);
            color: #FFFFFF;
            width: 44px;
            height: 44px;
            border-radius: 12px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1.4rem;
            box-shadow: 0 4px 10px rgba(21, 101, 192, 0.25);
        }
        .hero-desc {
            color: #64748B;
            font-size: 1rem;
            margin-bottom: 0.6rem;
        }
        .hero-meta {
            font-size: 0.85rem;
            color: #475569;
            margin-top: 0.4rem;
        }

        /* Tùy chỉnh thanh tab/radio ngang ở giữa */
        div[role="radiogroup"] {
            justify-content: center;
            gap: 0.5rem;
            margin-bottom: 0.75rem;
        }

        /* Nút bấm lớn kiểu viên thuốc màu xanh dương */
        div.stButton > button,
        div.stDownloadButton > button {
            background-color: #1565C0;
            color: #FFFFFF;
            border: none;
            border-radius: 999px;
            padding: 0.55rem 1.8rem;
            font-weight: 700;
            font-size: 0.95rem;
            transition: all 0.2s ease;
        }
        div.stButton > button:hover,
        div.stDownloadButton > button:hover {
            background-color: #0B3C74;
            color: #FFFFFF;
            box-shadow: 0 4px 12px rgba(11, 60, 116, 0.25);
        }

        /* Tùy chỉnh ô kéo thả file uploader */
        section[data-testid="stFileUploaderDropzone"] {
            background-color: #F0F7FF;
            border: 2px dashed #60A5FA;
            border-radius: 16px;
            padding: 1.5rem;
        }

        /* Thẻ kết quả */
        .result-card {
            background-color: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .result-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.6px;
        }
        .result-word {
            font-size: 2.3rem;
            font-weight: 800;
            color: #0B3C74;
            margin: 0.2rem 0 0.5rem 0;
        }
        .conf-bar-bg {
            width: 100%;
            height: 9px;
            background-color: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.45rem;
        }
        .conf-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #1565C0, #10B981);
            border-radius: 999px;
        }
        .sentence-pill {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 12px;
            padding: 0.75rem 1rem;
            color: #0B3C74;
            font-weight: 600;
            font-size: 1rem;
            margin-top: 0.35rem;
        }

        /* Khu vực 3 bước hướng dẫn phía dưới */
        .steps-heading {
            text-align: center;
            font-size: 1.35rem;
            font-weight: 800;
            color: #0F172A;
            margin: 2rem 0 1.25rem 0;
        }
        .step-card {
            text-align: center;
            padding: 1rem 1.2rem;
        }
        .step-circle {
            width: 44px;
            height: 44px;
            background-color: #1565C0;
            color: #FFFFFF;
            font-size: 1.2rem;
            font-weight: 800;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 10px rgba(21, 101, 192, 0.25);
        }
        .step-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0B3C74;
            margin-bottom: 0.35rem;
        }
        .step-desc {
            font-size: 0.9rem;
            color: #64748B;
            line-height: 1.5;
        }

        /* Bo góc ảnh kết quả */
        div[data-testid="stImage"] img {
            border-radius: 14px;
            border: 1px solid #CBD5E1;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# 3. Danh sách 8 lớp chuẩn (ID 0 -> 7)
TEN_HIEN_THI = {
    0: "Bạn",
    1: "Xin lỗi",
    2: "Uống",
    3: "Tên",
    4: "Việt Nam",
    5: "Cảm ơn",
    6: "Đói bụng",
    7: "Ăn"
}

# Khởi tạo session_state
if "lich_su_chi_tiet" not in st.session_state:
    st.session_state.lich_su_chi_tiet = []
if "chuoi_cau" not in st.session_state:
    st.session_state.chuoi_cau = []
if "nhan_da_doc" not in st.session_state:
    st.session_state.nhan_da_doc = ""
if "fps_gan_nhat" not in st.session_state:
    st.session_state.fps_gan_nhat = 0.0

# 4. Nạp mô hình YOLOv8n một lần
@st.cache_resource
def tai_mo_hinh():
    return YOLO("best.pt")

# 5. Tạo âm thanh tiếng Việt (gTTS)
@st.cache_data
def tao_am_thanh_tieng_viet(van_ban):
    tts = gTTS(text=van_ban, lang="vi")
    bo_dem = io.BytesIO()
    tts.write_to_fp(bo_dem)
    bo_dem.seek(0)
    return bo_dem.read()

# 6. Hàm suy luận trên một khung hình
def nhan_dien_khung_hinh(anh_bgr, model, nguong_conf, nguong_iou):
    t_bat_dau = time.time()
    ket_qua = model.predict(
        source=anh_bgr,
        imgsz=640,
        conf=nguong_conf,
        iou=nguong_iou,
        verbose=False
    )[0]
    thoi_gian_xu_ly = max(time.time() - t_bat_dau, 1e-5)
    fps = 1.0 / thoi_gian_xu_ly

    anh_ve = ket_qua.plot()
    danh_sach_phat_hien = []

    for box in ket_qua.boxes:
        cls_id = int(box.cls[0])
        do_tin_cay = float(box.conf[0])
        ten_vi = TEN_HIEN_THI.get(cls_id, ket_qua.names[cls_id])
        danh_sach_phat_hien.append({
            "Ký hiệu": ten_vi,
            "ID": cls_id,
            "Độ tin cậy (%)": round(do_tin_cay * 100, 1)
        })

    danh_sach_phat_hien.sort(key=lambda x: x["Độ tin cậy (%)"], reverse=True)
    return anh_ve, danh_sach_phat_hien, fps

def cap_nhat_lich_su(nhan_chinh, conf_chinh):
    thoi_gian = datetime.now().strftime("%H:%M:%S")
    if not st.session_state.chuoi_cau or st.session_state.chuoi_cau[-1] != nhan_chinh:
        st.session_state.chuoi_cau.append(nhan_chinh)
        st.session_state.chuoi_cau = st.session_state.chuoi_cau[-12:]
        st.session_state.lich_su_chi_tiet.insert(0, {
            "Thời gian": thoi_gian,
            "Ký hiệu": nhan_chinh,
            "Độ tin cậy": f"{conf_chinh:.1f}%"
        })
        st.session_state.lich_su_chi_tiet = st.session_state.lich_su_chi_tiet[:6]

def hien_thi_ket_qua_dep(anh_ve, phat_hien, fps, bat_am_thanh, khoa_am_thanh):
    st.markdown("<br>", unsafe_allow_html=True)
    c_trai, c_phai = st.columns([1.3, 1.0], gap="large")

    with c_trai:
        st.image(
            cv2.cvtColor(anh_ve, cv2.COLOR_BGR2RGB),
            caption=f"Kết quả nhận diện YOLOv8n • Tốc độ: {fps:.1f} FPS",
            use_container_width=True
        )

    with c_phai:
        if phat_hien:
            top1 = phat_hien[0]
            nhan_chinh = top1["Ký hiệu"]
            conf_chinh = top1["Độ tin cậy (%)"]
            cap_nhat_lich_su(nhan_chinh, conf_chinh)

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">🎯 Ký hiệu nhận diện chính</div>
                    <div class="result-word">{nhan_chinh}</div>
                    <div class="conf-bar-bg">
                        <div class="conf-bar-fill" style="width: {min(conf_chinh, 100)}%;"></div>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.88rem; color:#475569; font-weight:600;">
                        <span>Độ tin cậy: {conf_chinh:.1f}%</span>
                        <span>{fps:.1f} FPS</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if bat_am_thanh:
                if khoa_am_thanh != "realtime" or nhan_chinh != st.session_state.nhan_da_doc:
                    st.session_state.nhan_da_doc = nhan_chinh
                    audio_bytes = tao_am_thanh_tieng_viet(nhan_chinh)
                    st.audio(audio_bytes, format="audio/mp3", autoplay=True)
        else:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">🎯 Trạng thái</div>
                    <div style="font-size:1.15rem; font-weight:700; color:#475569; margin:0.6rem 0;">
                        Chưa phát hiện cử chỉ tay đạt ngưỡng
                    </div>
                    <div style="font-size:0.85rem; color:#64748B;">Tốc độ xử lý: {fps:.1f} FPS</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Khung ghép câu & nút xuất văn bản
        chuoi = " — ".join(st.session_state.chuoi_cau) if st.session_state.chuoi_cau else "Chưa có ký hiệu nào..."
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">💬 Chuỗi câu ghép</div>
                <div class="sentence-pill">{chuoi}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.session_state.chuoi_cau:
                st.download_button(
                    "📄 Xuất file .txt",
                    data=" ".join(st.session_state.chuoi_cau).encode("utf-8"),
                    file_name="ket_qua_vsl.txt",
                    mime="text/plain",
                    use_container_width=True
                )
        with col_btn2:
            if st.button("🗑️ Xóa lịch sử", use_container_width=True):
                st.session_state.lich_su_chi_tiet = []
                st.session_state.chuoi_cau = []
                st.session_state.nhan_da_doc = ""
                st.rerun()

# ================= THANH NAVBAR TRÊN CÙNG =================
st.markdown(
    """
    <div class="top-navbar">
        <div class="nav-brand">
            <span class="nav-icon-box">🤟</span>
            <span>VSL Converter</span>
        </div>
        <div style="color:#475569; font-size:0.9rem; font-weight:600;">
            SV: Phạm Quang Duy (DTC235200139) &nbsp;•&nbsp; GVHD: TS. Quách Xuân Trưởng
        </div>
        <div class="nav-badge">YOLOv8n • ICTU</div>
    </div>
    """,
    unsafe_allow_html=True
)

# ================= KHUNG HERO VIỀN NÉT ĐỨT =================
st.markdown(
    """
    <div class="hero-dashed-box">
        <div class="hero-logo-title">
            <span class="hero-logo-square">🤟</span>
            <span>Nhận diện Ngôn ngữ Ký hiệu VSL</span>
        </div>
        <div class="hero-desc">
            Chuyển đổi cử chỉ tay sang văn bản và giọng nói tiếng Việt chỉ trong vài giây.
        </div>
        <div class="hero-meta">
            Hỗ trợ 8 lớp VSL chuẩn: <b>Bạn, Xin lỗi, Uống, Tên, Việt Nam, Cảm ơn, Đói bụng, Ăn</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Thanh chuyển chế độ ngang ở giữa
che_do = st.radio(
    "Chọn chế độ:",
    ["Tải ảnh tĩnh", "Chụp qua Webcam", "Webcam trực tiếp (Local)", "Danh sách 8 lớp"],
    horizontal=True,
    label_visibility="collapsed"
)

# Bộ tùy chỉnh thu gọn gọn gàng
with st.expander("⚙️ Cài đặt nâng cao (Confidence, IoU, Giọng nói gTTS)"):
    s1, s2, s3 = st.columns([1.2, 1.2, 1])
    with s1:
        nguong_conf = st.slider("Ngưỡng tin cậy (Confidence):", 0.20, 0.90, 0.50, 0.05)
    with s2:
        nguong_iou = st.slider("Ngưỡng IoU:", 0.20, 0.90, 0.45, 0.05)
    with s3:
        st.markdown("<br>", unsafe_allow_html=True)
        bat_am_thanh = st.toggle("Phát giọng nói (gTTS)", value=True)

# Nạp mô hình YOLOv8n
try:
    model = tai_mo_hinh()
except Exception as e:
    st.error(f"Không nạp được tệp 'best.pt' trong thư mục hiện tại. Chi tiết: {e}")
    st.stop()

# ================= NỘI DUNG TỪNG CHẾ ĐỘ =================
if che_do == "Tải ảnh tĩnh":
    file_anh = st.file_uploader(
        "Kéo thả hoặc bấm để chọn ảnh cử chỉ tay (JPG, PNG)",
        type=["jpg", "jpeg", "png"]
    )
    if file_anh is not None:
        anh_pil = Image.open(file_anh).convert("RGB")
        anh_bgr = cv2.cvtColor(np.array(anh_pil), cv2.COLOR_RGB2BGR)
        anh_ve, phat_hien, fps = nhan_dien_khung_hinh(anh_bgr, model, nguong_conf, nguong_iou)
        st.session_state.fps_gan_nhat = fps
        hien_thi_ket_qua_dep(anh_ve, phat_hien, fps, bat_am_thanh, "static")

elif che_do == "Chụp qua Webcam":
    anh_cam = st.camera_input("Đưa bàn tay vào giữa khung hình và bấm chụp")
    if anh_cam is not None:
        anh_pil = Image.open(anh_cam).convert("RGB")
        anh_bgr = cv2.cvtColor(np.array(anh_pil), cv2.COLOR_RGB2BGR)
        anh_ve, phat_hien, fps = nhan_dien_khung_hinh(anh_bgr, model, nguong_conf, nguong_iou)
        st.session_state.fps_gan_nhat = fps
        hien_thi_ket_qua_dep(anh_ve, phat_hien, fps, bat_am_thanh, "camera_shot")

elif che_do == "Webcam trực tiếp (Local)":
    chay_cam = st.toggle("Bật Webcam nhận diện liên tục", value=False)
    st.caption("Lưu ý: Chế độ luồng trực tiếp `cv2.VideoCapture(0)` dùng khi chạy trên máy cá nhân. Trên Streamlit Cloud, vui lòng chọn tab **Chụp qua Webcam**.")
    if chay_cam:
        vung_live = st.empty()
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Không mở được Webcam. Nếu đang xem trên web cloud, hãy chuyển sang tab **Chụp qua Webcam**.")
        else:
            while chay_cam:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Mất tín hiệu từ Webcam.")
                    break
                frame = cv2.flip(frame, 1)
                anh_ve, phat_hien, fps = nhan_dien_khung_hinh(frame, model, nguong_conf, nguong_iou)
                with vung_live.container():
                    hien_thi_ket_qua_dep(anh_ve, phat_hien, fps, bat_am_thanh, "realtime")
            cap.release()

else:
    st.markdown("#### Danh sách 8 lớp ngôn ngữ ký hiệu VSL được huấn luyện")
    bang_lop = [{"ID": k, "Tên ký hiệu tiếng Việt": v} for k, v in TEN_HIEN_THI.items()]
    st.dataframe(bang_lop, use_container_width=True, hide_index=True)

# ================= PHẦN 3 BƯỚC HƯỚNG DẪN DƯỚI CÙNG =================
st.markdown('<div class="steps-heading">Cách sử dụng Hệ thống Nhận diện VSL</div>', unsafe_allow_html=True)
b1, b2, b3 = st.columns(3, gap="large")

with b1:
    st.markdown(
        """
        <div class="step-card">
            <div class="step-circle">1</div>
            <div class="step-title">Chọn nguồn đầu vào</div>
            <div class="step-desc">
                Tải lên ảnh cử chỉ tay rõ nét (JPG/PNG) hoặc mở camera trực tiếp để chụp khung hình cần nhận diện.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with b2:
    st.markdown(
        """
        <div class="step-card">
            <div class="step-circle">2</div>
            <div class="step-title">AI phân tích tức thì</div>
            <div class="step-desc">
                Mô hình YOLOv8n tự động định vị bàn tay, vẽ khung Bounding Box và tính toán độ tin cậy cho từng ký hiệu.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with b3:
    st.markdown(
        """
        <div class="step-card">
            <div class="step-circle">3</div>
            <div class="step-title">Nhận kết quả & Nghe</div>
            <div class="step-desc">
                Xem từ tiếng Việt, nghe giọng đọc tự động (gTTS), ghép thành câu và xuất tệp văn bản (.txt) nhanh chóng.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
