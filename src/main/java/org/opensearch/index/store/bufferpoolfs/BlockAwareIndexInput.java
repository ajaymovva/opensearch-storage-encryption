/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
package org.opensearch.index.store.bufferpoolfs;

import java.io.IOException;

import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.RandomAccessInput;

/**
 * Presents a single logical file view over multiple block-file IndexInputs.
 *
 * <p>Each block file has its own {@link CachedMemorySegmentIndexInput} with independent
 * cache, read-ahead, and encryption state. This wrapper routes reads to the correct
 * delegate based on the logical file offset.
 */
public final class BlockAwareIndexInput extends IndexInput implements RandomAccessInput {

    private final IndexInput[] delegates;
    private final long totalLength;
    private final int blockSizePower;
    private final long blockSize;
    private final long blockMask;

    private long curPosition;

    /**
     * @param resourceDescription description for debugging
     * @param delegates           one IndexInput per block file, in order
     * @param totalLength         total logical content length
     * @param blockSizePower      power of 2 for block size (e.g., 23 for 8MB)
     */
    public BlockAwareIndexInput(String resourceDescription, IndexInput[] delegates, long totalLength, int blockSizePower) {
        super(resourceDescription);
        this.delegates = delegates;
        this.totalLength = totalLength;
        this.blockSizePower = blockSizePower;
        this.blockSize = 1L << blockSizePower;
        this.blockMask = blockSize - 1;
    }

    private IndexInput delegateFor(long pos) throws IOException {
        int idx = (int) (pos >>> blockSizePower);
        if (idx >= delegates.length) throw new IOException("Position " + pos + " beyond last block");
        delegates[idx].seek(pos & blockMask);
        return delegates[idx];
    }

    private long remainingInBlock(long pos) {
        int idx = (int) (pos >>> blockSizePower);
        if (idx >= delegates.length) return 0;
        return ((long) idx << blockSizePower) + delegates[idx].length() - pos;
    }

    @Override
    public byte readByte() throws IOException {
        IndexInput d = delegateFor(curPosition);
        byte v = d.readByte();
        curPosition++;
        return v;
    }

    @Override
    public void readBytes(byte[] b, int offset, int len) throws IOException {
        int remaining = len;
        int bufOff = offset;
        while (remaining > 0) {
            IndexInput d = delegateFor(curPosition);
            int avail = (int) Math.min(remaining, remainingInBlock(curPosition));
            d.readBytes(b, bufOff, avail);
            curPosition += avail;
            bufOff += avail;
            remaining -= avail;
        }
    }

    @Override
    public short readShort() throws IOException {
        if (remainingInBlock(curPosition) < Short.BYTES) return super.readShort();
        IndexInput d = delegateFor(curPosition);
        short v = d.readShort();
        curPosition += Short.BYTES;
        return v;
    }

    @Override
    public int readInt() throws IOException {
        if (remainingInBlock(curPosition) < Integer.BYTES) return super.readInt();
        IndexInput d = delegateFor(curPosition);
        int v = d.readInt();
        curPosition += Integer.BYTES;
        return v;
    }

    @Override
    public long readLong() throws IOException {
        if (remainingInBlock(curPosition) < Long.BYTES) return super.readLong();
        IndexInput d = delegateFor(curPosition);
        long v = d.readLong();
        curPosition += Long.BYTES;
        return v;
    }

    @Override
    public byte readByte(long pos) throws IOException {
        return delegateFor(pos).readByte();
    }

    @Override
    public short readShort(long pos) throws IOException {
        if (remainingInBlock(pos) < Short.BYTES) {
            long saved = curPosition;
            try { seek(pos); return readShort(); } finally { seek(saved); }
        }
        return delegateFor(pos).readShort();
    }

    @Override
    public int readInt(long pos) throws IOException {
        if (remainingInBlock(pos) < Integer.BYTES) {
            long saved = curPosition;
            try { seek(pos); return readInt(); } finally { seek(saved); }
        }
        return delegateFor(pos).readInt();
    }

    @Override
    public long readLong(long pos) throws IOException {
        if (remainingInBlock(pos) < Long.BYTES) {
            long saved = curPosition;
            try { seek(pos); return readLong(); } finally { seek(saved); }
        }
        return delegateFor(pos).readLong();
    }

    @Override
    public long getFilePointer() { return curPosition; }

    @Override
    public void seek(long pos) throws IOException {
        if (pos < 0 || pos > totalLength) throw new IOException("seek(" + pos + ") out of bounds [0," + totalLength + "]");
        curPosition = pos;
    }

    @Override
    public long length() { return totalLength; }

    @Override
    public IndexInput slice(String desc, long offset, long length) throws IOException {
        if (offset < 0 || length < 0 || offset + length > totalLength)
            throw new IllegalArgumentException("slice out of bounds: offset=" + offset + ",length=" + length + ",fileLength=" + totalLength);

        // If slice fits entirely within one block, delegate directly
        int startBlock = (int) (offset >>> blockSizePower);
        int endBlock = (int) ((offset + length - 1) >>> blockSizePower);
        if (startBlock == endBlock && length > 0) {
            long offsetInBlock = offset & blockMask;
            return delegates[startBlock].slice(getFullSliceDescription(desc), offsetInBlock, length);
        }

        // Cross-block slice: wrap a clone
        BlockAwareIndexInput cloned = this.clone();
        return new SlicedIndexInput(getFullSliceDescription(desc), cloned, offset, length);
    }

    @Override
    public BlockAwareIndexInput clone() {
        IndexInput[] cloned = new IndexInput[delegates.length];
        for (int i = 0; i < delegates.length; i++) cloned[i] = delegates[i].clone();
        BlockAwareIndexInput c = new BlockAwareIndexInput(toString(), cloned, totalLength, blockSizePower);
        c.curPosition = this.curPosition;
        return c;
    }

    @Override
    public void close() throws IOException {
        for (IndexInput d : delegates) d.close();
    }

    private static final class SlicedIndexInput extends IndexInput implements RandomAccessInput {
        private final BlockAwareIndexInput parent;
        private final long offset;
        private final long length;
        private long pos;

        SlicedIndexInput(String desc, BlockAwareIndexInput parent, long offset, long length) {
            super(desc);
            this.parent = parent;
            this.offset = offset;
            this.length = length;
        }

        @Override public byte readByte() throws IOException { parent.seek(offset + pos); byte v = parent.readByte(); pos++; return v; }
        @Override public void readBytes(byte[] b, int o, int l) throws IOException { parent.seek(offset + pos); parent.readBytes(b, o, l); pos += l; }
        @Override public byte readByte(long p) throws IOException { return parent.readByte(offset + p); }
        @Override public short readShort(long p) throws IOException { return parent.readShort(offset + p); }
        @Override public int readInt(long p) throws IOException { return parent.readInt(offset + p); }
        @Override public long readLong(long p) throws IOException { return parent.readLong(offset + p); }
        @Override public long getFilePointer() { return pos; }
        @Override public void seek(long p) { pos = p; }
        @Override public long length() { return length; }
        @Override public IndexInput slice(String d, long o, long l) throws IOException {
            if (o < 0 || l < 0 || o + l > length) throw new IllegalArgumentException("slice out of bounds");
            return new SlicedIndexInput(getFullSliceDescription(d), parent, offset + o, l);
        }
        @Override public IndexInput clone() { SlicedIndexInput c = new SlicedIndexInput(toString(), parent.clone(), offset, length); c.pos = pos; return c; }
        @Override public void close() throws IOException { parent.close(); }
    }
}
