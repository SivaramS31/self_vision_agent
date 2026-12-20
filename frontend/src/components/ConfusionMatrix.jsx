import React from 'react';

export default function ConfusionMatrix({ matrix, classNames, title }) {
  if (!matrix || !matrix.length) return null;
  const maxVal = Math.max(1, ...matrix.flat());

  return (
    <div className="card p-4 overflow-x-auto">
      {title && <h4 className="text-sm font-semibold text-slate-800 mb-3">{title}</h4>}
      <table className="w-full border-collapse text-[11px]">
        <thead>
          <tr>
            <th className="p-1 text-left font-medium text-slate-400">True \ Pred</th>
            {classNames.map((c) => (
              <th key={c} className="p-1 text-center font-medium text-slate-600">
                {c.slice(0, 4)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              <td className="p-1 pr-2 font-medium text-slate-700 whitespace-nowrap">
                {classNames[i]}
              </td>
              {row.map((val, j) => {
                const alpha = val === 0 ? 0 : Math.max(0.12, val / maxVal);
                const isDiag = i === j;
                const bg =
                  val === 0
                    ? 'rgba(248,250,252,1)'
                    : isDiag
                    ? `rgba(16,185,129,${alpha.toFixed(2)})`
                    : `rgba(244,63,94,${Math.min(0.85, alpha * 1.4).toFixed(2)})`;
                const text = alpha > 0.55 ? 'text-white font-semibold' : 'text-slate-700';
                return (
                  <td
                    key={j}
                    title={`True: ${classNames[i]}, Pred: ${classNames[j]} -> ${val}`}
                    className={`p-1.5 text-center border border-white rounded-sm ${text}`}
                    style={{ backgroundColor: bg }}
                  >
                    {val}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
