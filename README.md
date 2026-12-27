# bellmpc-lab

Mô hình exact nhỏ của **Bayesian MPC chuẩn bị trạng thái Bell hai
qubit dưới decoherence và coupling trao đổi không chắc chắn**: coupling
chỉ biết qua dữ liệu đo hữu hạn shot, posterior được cập nhật bằng
batch đo, rồi dãy điều khiển bị chặn được đánh giá trên các coupling
khả thi trước deadline cố định. Lấy cảm hứng từ abstract của
*Bayesian MPC for Two-Qubit Bell-State Preparation under Decoherence
and Exchange-Coupling Uncertainty* (arXiv:2612.38341, nộp 23/12/2026).

Lab này **không tái lập** mô hình Lindblad, cận độ nhạy trace-distance
hay số liệu mô phỏng của bài báo (chỉ đọc abstract; khẳng định BMPC
thắng nominal MPC ở cả lệch coupling thấp và cao, lợi ích chủ yếu từ
cập nhật posterior chứ không phải trung bình hoá scenario, robust
thắng ở lệch cao nhưng thua ở lệch thấp là của tác giả). Nó hình thức
hoá chính các cơ chế abstract nêu, trong số học hữu tỉ exact
(`Fraction`, thư viện chuẩn thuần):

- **Trạng thái** `s = (a, b)`, `a = cos(2θ)`, `b = sin(2θ)` cho
  `|ψ⟩ = cos θ|00⟩ + sin θ|11⟩`; đích Bell là `b = 1`, fidelity
  `F = (1 + b)/2`. Một khoảng điều khiển `u ∈ {−1, −1/2, 0, 1/2, 1}`
  với coupling `g` quay `s` theo góc Cayley `tan(φ/2) = g·u·k`
  (`k = 1/2`) nên cos/sin hữu tỉ theo `g`; decoherence (dephasing)
  nhân `b` với `d = 19/20` mỗi khoảng. Deadline `T = 6` khoảng.
- **Coupling** là một trong 5 giả thuyết `{1/2, 3/4, 1, 5/4, 3/2}`.
  Probe pulse đo `n` shot cho số đếm nhị thức với xác suất phụ thuộc
  `g` (đo population `|11⟩` mặc định, hoặc đo coherence); posterior
  cập nhật Bayes exact.
- **Chính sách đối chiếu**: nominal MPC (lập kế hoạch tại `g = 1`),
  fixed-prior ensemble (kỳ vọng theo prior, không cập nhật),
  certainty-equivalent (lập kế hoạch tại trung bình posterior),
  robust minimax trên support, Bayesian MPC (tối đa kỳ vọng fidelity
  theo posterior) và oracle biết coupling. Kế hoạch tối ưu exact trên
  frontier Pareto (86/15.625 dãy); fidelity kỳ vọng exact trên mọi kết
  quả shot. Thêm DP thích ứng xen kẽ đo/điều khiển, nén scenario
  top-m, local search từ dãy nominal, census độ nhạy và aliasing.

## Chạy

```bash
python3 -m unittest discover -s tests   # 26 test
python3 -m benchmarks.run               # 10 bảng exact (~67 giây)
```

## Phát hiện chính (exact, trong mô hình này)

1. **Cập nhật posterior là nguồn lợi ích, trung bình hoá scenario
   thì không.** Prior đều: dãy ensemble tối ưu *trùng* dãy nominal
   (0,9164), nên ensemble không hơn nominal chút nào; BMPC n=8 shot
   đạt 0,9260, n=16 đạt 0,9341, n=64 đạt 0,9486 so oracle 0,9587.
   CE nằm giữa (0,9192 ở n=8) và **hại hơn không học khi ít shot**
   (n=2: 0,9085 < nominal 0,9164) trong khi BMPC vẫn hơn nominal ở
   mọi n. Prior bimodal: CE tụt dưới ensemble theo trung bình
   (0,9153 < 0,9161) còn BMPC vẫn thắng (0,9166); prior lệch thấp:
   CE 0,8688 thua cả ensemble 0,8804, BMPC 0,9084 cứu được phần lớn.
2. **BMPC tối đa trung bình nhưng hy sinh worst-case.** Ở n=8/16,
   min theo true-g của BMPC là 0,8577/0,8975, thua CE 0,8966/0,9148
   dù trung bình cao hơn — posterior-expected planning bỏ rơi giả
   thuyết biên `g = 1/2`. Robust minimax chỉ thắng nominal ở min
   (0,8265 so 0,8147) và trả giá trung bình đắt (0,8813); một khi có
   ≥8 shot, cả CE lẫn BMPC đều vượt robust ở cả mean lẫn min.
3. **Giá trị shot không đơn điệu và bão hoà chậm.** Gain biên mỗi
   shot tăng ở 24/63 bước (đỉnh 0,003616 tại shot thứ 4, đáy
   0,000071) vì dãy tối ưu nhảy rời rạc khi posterior qua ngưỡng.
   Chi phí shot 0,001/0,0005/0,0002 cho n tối ưu 12/23/47. Probe mạnh
   hơn luôn tốt hơn trong dải quét (kp=1/4→3/2: BMPC n=8
   0,9169→0,9342); probe yếu kp=1/4 gần như vô ích ở n=8.
4. **Decoherence là regularizer, không chỉ là nhiễu.** Không
   decoherence (d=1): có 21 dãy nominal gần-tối-ưu (trong 1/1000) mà
   fidelity tại g=1/2 trải 0,1839–0,8421 — dãy solver chọn quay vòng
   âm quanh vòng tròn và sụp đổ khi coupling lệch (nominal mean
   0,6092, min 0,1839). Chỉ cần d=19/20, nghiệm nominal duy nhất và
   bền (mean 0,9164). Ngược lại decoherence mạnh xoá giá trị học:
   d=7/10, BMPC n=8 chỉ hơn nominal 0,7897 so 0,7857. Oracle luôn
   chờ tới cuối mới pulse vì idle trước khi tạo coherence là miễn
   phí — deadline dài hơn nhu cầu pulse không đổi kết quả.
5. **Ngoài support, CE thắng BMPC ở phía thấp.** True g=1/4 (support
   bắt đầu 1/2): CE 0,7648 > BMPC 0,7560 > robust 0,6850; g=3:
   BMPC ≈ CE ≈ 0,748, nominal sụp 0,4562, oracle 0,9560. Posterior
   dồn vào biên support gần nhất nên BMPC lập kế hoạch cho biên đó,
   còn trung bình posterior của CE ít nhất còn dịch theo hướng đúng.
6. **Nén scenario rẻ, solver cục bộ thì không.** Top-4/5 giả thuyết
   cho cùng kết quả (0,9341), top-3 mất 0,0018, top-1 (MAP) mất
   0,0123 nhưng min lại cao hơn bản đầy đủ (0,9098 so 0,8975).
   Local search một-toạ-độ từ dãy nominal kẹt ở 13/17 posterior
   n=16, gap tối đa 0,0276 — stationarity error lớn hơn toàn bộ lợi
   ích học ở n=8 (0,0096).
7. **Độ nhạy fidelity theo coupling bị chặn nhưng không nhỏ.**
   Trên frontier, `max |ΔF| / |Δg|` tệ nhất 1,0122 (g=1 so 5/4);
   cặp xa nhất 1/2–3/2 cho |ΔF| tới 0,7466. Probe coherence alias
   exact: p(g=1) = p(g=4) = 9/10, nên với support mở rộng
   {1/2, 1, 2, 4} BMPC đo coherence tại g=4 chỉ đạt 0,8948 so đo
   population 0,9672 — chọn observable đo quyết định tính nhận dạng
   được, không chỉ số shot.
8. **Thích ứng xen kẽ không thắng đo-trước khi probe độc lập trạng
   thái.** DP tối ưu xen kẽ đo/điều khiển bằng exact open-loop
   đo-interval-đầu-rồi-lập-kế-hoạch (T=4, batch 4: 0,9205 = 0,9205);
   chia shot thành 2 batch tốn thêm một interval nên thua
   (0,9204), và ở T=3 batch 2 shot không đáng một interval
   (0,9164 = ensemble). Giá trị của MPC thích ứng phải đến từ thông
   tin phụ thuộc trạng thái/quỹ đạo, không phải từ việc replanning
   tự nó. Control gain k=3/4 tốt nhất trong dải quét (BMPC n=8
   0,9393); bỏ mức điều khiển ±1/2 làm oracle tụt 0,9587→0,9472.

## English summary

Exact small model of Bayesian MPC for two-qubit Bell-state
preparation under dephasing and exchange-coupling uncertainty,
inspired by the abstract of arXiv:2612.38341; the paper's Lindblad
model, sensitivity bounds and simulation numbers are not reproduced.
Cayley rotations keep every fidelity rational in the coupling, probe
shots update a discrete coupling posterior exactly, and nominal /
fixed-prior ensemble / certainty-equivalent / robust / Bayesian MPC /
oracle policies are compared in exact expectation over shot outcomes,
with an interleaved measure/control DP, scenario compression, local
search and sensitivity/aliasing censuses. Headline findings: posterior
updating carries the gains (the uniform-prior ensemble sequence
equals the nominal one; certainty-equivalent planning hurts with few
shots and under bimodal or wrong priors while BMPC does not); BMPC
maximises the mean but sacrifices the worst-case hypothesis to CE;
per-shot value is non-monotone (increases in 24/63 steps); dephasing
regularises an otherwise degenerate, fragile nominal optimum;
outside the prior support CE beats BMPC on the low side; top-m
scenario compression is nearly free while local-search stationarity
error exceeds the whole learning gain; coherence probing aliases
g=1 and g=4 exactly; and interleaved adaptivity cannot beat
measure-first open loop when probe information is state-independent.
