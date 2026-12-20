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
    page_title="Hệ thống Nhận diện Ngôn ngữ Ký hiệu VSL - YOLOv8",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CSS tùy chỉnh giao diện hiện đại, đồng bộ màu sắc ICTU
st.markdown(
    """
    <style>
        /* Nền tổng thể & khoảng cách */
        .stApp {
            background-color: #F4F7FB;
        }
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .sidebar-brand {
            padding: 0.25rem 0 0.75rem 0;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 1rem;
        }
        .sidebar-brand-title {
            font-size: 1.15rem;
            font-weight: 800;
            color: #0B3C74;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.8rem;
            color: #64748B;
            margin: 0;
        }

        /* Banner tiêu đề chính */
        .hero-banner {
            background: linear-gradient(135deg, #0B3C74 0%, #1565C0 100%);
            color: #FFFFFF;
            padding: 1.25rem 1.75rem;
            border-radius: 14px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 4px 14px rgba(11, 60, 116, 0.15);
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: 0.3px;
            margin: 0 0 0.25rem 0;
        }
        .hero-subtitle {
            font-size: 0.9rem;
            color: #DBEAFE;
            margin: 0;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.35);
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            white-space: nowrap;
        }

        /* Tiêu đề khu vực */
        .section-label {
            font-size: 0.82rem;
            font-weight: 700;
            color: #334155;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 0.45rem;
        }

        /* Thẻ Card trắng */
        .ui-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.9rem;
        }
        .card-header {
            font-size: 0.78rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 0.4rem;
        }
        .big-result {
            font-size: 2.1rem;
            font-weight: 800;
            color: #0B3C74;
            text-align: center;
            margin: 0.3rem 0 0.6rem 0;
        }
        .progress-track {
            width: 100%;
            height: 8px;
            background-color: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.45rem;
        }
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #10B981, #059669);
            border-radius: 999px;
        }
        .meta-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            color: #475569;
            font-weight: 600;
        }

        /* Hộp ghép câu */
        .sentence-box {
            background-color: #F0F7FF;
            border: 1px solid #BFDBFE;
            border-radius: 10px;
            padding: 0.75rem 1rem;
            font-size: 1rem;
            font-weight: 600;
            color: #0B3C74;
            min-height: 46px;
            word-wrap: break-word;
        }

        /* Badge trạng thái Sidebar */
        .status-pill {
            display: flex;
            align-items: center;
            gap: 8px;
            background-color: #ECFDF5;
            border: 1px solid #A7F3D0;
            color: #065F46;
            padding: 0.5rem 0.75rem;
            border-radius: 10px;
            font-size: 0.82rem;
            font-weight: 600;
            margin: 0.6rem 0;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            background-color: #10B981;
            border-radius: 50%;
            display: inline-block;
        }

        /* Căn chỉnh ảnh bo góc */
        div[data-testid="stImage"] img {
            border-radius: 12px;
            border: 1px solid #E2E8F0;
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

# 7. Hàm hiển thị kết quả cột phải (đồng bộ 3 thẻ)
def ve_cot_phai(vung_phai, phat_hien, fps, bat_am_thanh, khoa_am_thanh):
    with vung_phai.container():
        # --- THẺ 1: KẾT QUẢ HIỆN TẠI ---
        if phat_hien:
            top1 = phat_hien[0]
            nhan_chinh = top1["Ký hiệu"]
            conf_chinh = top1["Độ tin cậy (%)"]
            cap_nhat_lich_su(nhan_chinh, conf_chinh)

            st.markdown(
                f"""
                <div class="ui-card">
                    <div class="card-header">🎯 Kết quả nhận diện</div>
                    <div class="big-result">{nhan_chinh}</div>
                    <div class="progress-track">
                        <div class="progress-fill" style="width: {min(conf_chinh, 100)}%;"></div>
                    </div>
                    <div class="meta-row">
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
                <div class="ui-card">
                    <div class="card-header">🎯 Kết quả nhận diện</div>
                    <div style="text-align:center; padding: 0.9rem 0; color:#64748B; font-weight:600;">
                        Chưa phát hiện cử chỉ tay đạt ngưỡng
                    </div>
                    <div class="meta-row">
                        <span>Trạng thái: Đang chờ</span>
                        <span>{fps:.1f} FPS</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # --- THẺ 2: GHÉP CÂU / THOẠI ---
        chuoi_hien_thi = " — ".join(st.session_state.chuoi_cau) if st.session_state.chuoi_cau else "Chưa có ký hiệu nào..."
        st.markdown(
            f"""
            <div class="ui-card">
                <div class="card-header">💬 Ghép câu / Thoại</div>
                <div class="sentence-box">{chuoi_hien_thi}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        if st.session_state.chuoi_cau:
            noi_dung_txt = " ".join(st.session_state.chuoi_cau)
            st.download_button(
                label="📄 Xuất văn bản (.txt)",
                data=noi_dung_txt.encode("utf-8"),
                file_name="ket_qua_vsl.txt",
                mime="text/plain",
                use_container_width=True
            )

        # --- THẺ 3: LỊCH SỬ GẦN ĐÂY ---
        st.markdown('<div class="section-label" style="margin-top:0.6rem;">🕒 Lịch sử gần đây</div>', unsafe_allow_html=True)
        if st.session_state.lich_su_chi_tiet:
            st.dataframe(
                st.session_state.lich_su_chi_tiet,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.caption("Chưa có lịch sử nhận diện trong phiên này.")


# ================= SIDEBAR ĐIỀU KHIỂN =================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <p class="sidebar-brand-title">🤟 VSL YOLOv8n</p>
            <p class="sidebar-brand-sub">Hệ thống nhận diện ký hiệu ICTU</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("**NGUỒN ĐẦU VÀO**")
    che_do = st.radio(
        "Chọn chế độ kiểm thử:",
        [
            "Tải ảnh tĩnh (JPG / PNG)",
            "Chụp ảnh qua Webcam",
            "Webcam trực tiếp (Local)"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("**CẤU HÌNH MÔ HÌNH**")
    nguong_conf = st.slider("Ngưỡng tin cậy (Confidence):", 0.20, 0.90, 0.50, 0.05)
    nguong_iou = st.slider("Ngưỡng IoU:", 0.20, 0.90, 0.45, 0.05)
    bat_am_thanh = st.toggle("Phát giọng nói (gTTS)", value=True)

    fps_hien_tai = st.session_state.get("fps_gan_nhat", 0.0)
    fps_text = f"{fps_hien_tai:.1f} FPS" if fps_hien_tai > 0 else "Sẵn sàng"
    st.markdown(
        f'<div class="status-pill"><span class="status-dot"></span>Hoạt động • {fps_text}</div>',
        unsafe_allow_html=True
    )

    if st.button("🗑️ Xóa lịch sử", use_container_width=True):
        st.session_state.lich_su_chi_tiet = []
        st.session_state.chuoi_cau = []
        st.session_state.nhan_da_doc = ""
        st.rerun()

    with st.expander("📋 Danh sách 8 lớp chuẩn VSL"):
        for idx, ten in TEN_HIEN_THI.items():
            st.write(f"**{idx}** : {ten}")


# ================= GIAO DIỆN CHÍNH =================
st.markdown(
    """
    <div class="hero-banner">
        <div>
            <p class="hero-title">HỆ THỐNG NHẬN DIỆN NGÔN NGỮ KÝ HIỆU TIẾNG VIỆT (VSL)</p>
            <p class="hero-subtitle">SV: <b>Phạm Quang Duy</b> (DTC235200139) – CN CNTT K22A &nbsp;|&nbsp; GVHD: <b>TS. Quách Xuân Trưởng</b> – ICTU</p>
        </div>
        <div class="hero-badge">YOLOv8n • Streamlit UI</div>
    </div>
    """,
    unsafe_allow_html=True
)

# Nạp mô hình
try:
    model = tai_mo_hinh()
except Exception as e:
    st.error(f"Không nạp được tệp 'best.pt' trong thư mục hiện tại. Chi tiết: {e}")
    st.stop()

# Chia bố cục 2 cột (Trái 60% - Phải 40%)
cot_trai, cot_phai = st.columns([1.45, 1.0], gap="large")

with cot_trai:
    st.markdown('<div class="section-label">📷 Khung hình nhận diện</div>', unsafe_allow_html=True)
    vung_trai = st.empty()

with cot_phai:
    st.markdown('<div class="section-label">📊 Kết quả & Ghép câu</div>', unsafe_allow_html=True)
    vung_phai = st.empty()

# --- CHẾ ĐỘ 1: TẢI ẢNH TĨNH ---
if che_do == "Tải ảnh tĩnh (JPG / PNG)":
    with cot_trai:
        file_anh = st.file_uploader("Tải ảnh cử chỉ tay để kiểm tra", type=["jpg", "jpeg", "png"])
    if file_anh is not None:
        anh_pil = Image.open(file_anh).convert("RGB")
        anh_bgr = cv2.cvtColor(np.array(anh_pil), cv2.COLOR_RGB2BGR)
        anh_ve, phat_hien, fps = nhan_dien_khung_hinh(anh_bgr, model, nguong_conf, nguong_iou)
        st.session_state.fps_gan_nhat = fps

        vung_trai.image(
            cv2.cvtColor(anh_ve, cv2.COLOR_BGR2RGB),
            caption=f"Ảnh sau nhận diện | Tốc độ: {fps:.1f} FPS",
            use_container_width=True
        )
        ve_cot_phai(vung_phai, phat_hien, fps, bat_am_thanh, "static")
    else:
        vung_trai.info("👆 Hãy tải lên một bức ảnh cử chỉ tay (JPG/PNG) ở ô phía trên để bắt đầu nhận diện.")
        ve_cot_phai(vung_phai, [], 0.0, False, "static")

# --- CHẾ ĐỘ 2: CHỤP ẢNH QUA WEBCAM ---
elif che_do == "Chụp ảnh qua Webcam":
    with cot_trai:
        anh_cam = st.camera_input("Đưa bàn tay vào khung hình và bấm chụp")
    if anh_cam is not None:
        anh_pil = Image.open(anh_cam).convert("RGB")
        anh_bgr = cv2.cvtColor(np.array(anh_pil), cv2.COLOR_RGB2BGR)
        anh_ve, phat_hien, fps = nhan_dien_khung_hinh(anh_bgr, model, nguong_conf, nguong_iou)
        st.session_state.fps_gan_nhat = fps

        vung_trai.image(
            cv2.cvtColor(anh_ve, cv2.COLOR_BGR2RGB),
            caption=f"Khung hình chụp | Tốc độ: {fps:.1f} FPS",
            use_container_width=True
        )
        ve_cot_phai(vung_phai, phat_hien, fps, bat_am_thanh, "camera_shot")
    else:
        ve_cot_phai(vung_phai, [], 0.0, False, "camera_shot")

# --- CHẾ ĐỘ 3: WEBCAM TRỰC TIẾP (CHẠY LOCAL) ---
else:
    with cot_trai:
        chay_cam = st.toggle("Bật Webcam nhận diện liên tục", value=False)
        st.caption("Lưu ý: Chế độ `cv2.VideoCapture(0)` hoạt động khi chạy trực tiếp trên máy cá nhân. Khi xem trên web cloud, hãy dùng chế độ **Chụp ảnh qua Webcam**.")

    if chay_cam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Không mở được Webcam. Nếu bạn đang chạy trên Streamlit Cloud, vui lòng chuyển sang chế độ **Chụp ảnh qua Webcam**.")
        else:
            while chay_cam:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Mất tín hiệu từ Webcam.")
                    break

                frame = cv2.flip(frame, 1)
                anh_ve, phat_hien, fps = nhan_dien_khung_hinh(frame, model, nguong_conf, nguong_iou)
                st.session_state.fps_gan_nhat = fps

                vung_trai.image(
                    cv2.cvtColor(anh_ve, cv2.COLOR_BGR2RGB),
                    caption=f"Webcam trực tiếp | Tốc độ: {fps:.1f} FPS",
                    use_container_width=True
                )
                ve_cot_phai(vung_phai, phat_hien, fps, bat_am_thanh, "realtime")
            cap.release()
    else:
        vung_trai.info("Bật công tắc phía trên để khởi động luồng Webcam trực tiếp.")
        ve_cot_phai(vung_phai, [], 0.0, False, "realtime")
