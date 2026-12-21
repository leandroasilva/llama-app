import AppKit

/// At-a-glance comparison of installed model storage and individual memory
/// projections. Models are loaded one at a time, so projections are not summed.
final class ModelMemorySummaryView: ItemView {
  init(models: [Model]) {
    super.init(frame: .zero)

    let totalDisk = models.reduce(Int64(0)) { $0 + $1.fileSize }
    let largest = models.max {
      let leftCtx = Double($0.effectiveCtxTier?.rawValue ?? 4_096)
      let rightCtx = Double($1.effectiveCtxTier?.rawValue ?? 4_096)
      return $0.runtimeMemoryUsageMb(ctxWindowTokens: leftCtx)
        < $1.runtimeMemoryUsageMb(ctxWindowTokens: rightCtx)
    }

    let title = Theme.secondaryLabel()
    title.stringValue = "Installed comparison"
    title.textColor = Theme.Colors.textPrimary
    let detail = Theme.secondaryLabel()
    detail.maximumNumberOfLines = 2
    detail.lineBreakMode = .byTruncatingTail
    if models.isEmpty {
      detail.stringValue = "\(Format.gigabytes(totalDisk)) on disk · memory estimates pending"
    } else {
      let largestName = largest.map { ModelIdParser.plainName($0.id, showTags: false) } ?? "—"
      let largestMb = largest?.runtimeMemoryUsageMb(
        ctxWindowTokens: Double(largest?.effectiveCtxTier?.rawValue ?? 4_096)) ?? 0
      let source = largest?.ctxBytesPer1kTokens ?? 0 > 0 ? "measured" : "file-size estimate"
      detail.stringValue = "\(Format.gigabytes(totalDisk)) disk · highest projection \(Format.memory(mb: largestMb)) · \(largestName) · \(source)"
    }
    detail.toolTip = "Disk total includes all installed models. RAM is the highest individual projection at its selected context, not a sum: unloaded models do not occupy runtime memory. A local profile is measured with llama.cpp; otherwise the projection uses a file-size fallback and may be less accurate."

    let stack = NSStackView(views: [title, detail])
    stack.orientation = .vertical
    stack.alignment = .leading
    stack.spacing = 2
    contentView.addSubview(stack)
    stack.pinToSuperview()
    widthAnchor.constraint(equalToConstant: Layout.menuWidth).isActive = true
    heightAnchor.constraint(equalToConstant: 42).isActive = true
  }

  required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }
  override var highlightEnabled: Bool { false }
}
