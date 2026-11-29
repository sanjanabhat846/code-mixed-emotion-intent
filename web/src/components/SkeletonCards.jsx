import React from "react";

export function SkeletonCards() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading analysis">
      <div className="rounded-2xl surface-card p-5 space-y-3">
        <div className="h-5 w-48 rounded-lg skeleton-shimmer" />
        <div className="flex flex-wrap gap-2">
          {Array.from({ length: 7 }).map((_, i) => (
            <div key={i} className="h-8 w-20 rounded-xl skeleton-shimmer" />
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 rounded-2xl surface-card p-5 space-y-3">
          <div className="h-5 w-40 rounded-lg skeleton-shimmer" />
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="h-6 w-full rounded-lg skeleton-shimmer" />
          ))}
        </div>
        <div className="rounded-2xl surface-card p-5 space-y-4">
          <div className="h-5 w-32 rounded-lg skeleton-shimmer" />
          <div className="h-24 w-24 rounded-full mx-auto skeleton-shimmer" />
        </div>
      </div>
    </div>
  );
}
